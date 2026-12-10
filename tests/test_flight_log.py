"""Unicorn ARMv7 + preset unit tests for the flight-log black-box recorder."""
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from z30_extensions.assembly import assemble
from z30_extensions.build import PRESETS, FEATURE_ORDER, FULL_FEATURES, resolve_presets
from z30_extensions.features.debug import flight_log as fl
from z30_extensions.features.menu.layout import SUCCESS
import read_flight_log as reader

try:
    from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_HOOK_CODE
    from unicorn.arm_const import (
        UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
        UC_ARM_REG_R4, UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7,
        UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10, UC_ARM_REG_R11,
        UC_ARM_REG_R12, UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC,
        UC_ARM_REG_CPSR,
    )
    HAS_UNICORN = True
except ImportError:
    HAS_UNICORN = False

CODE_BASE = 0x20000000
RING_ADDR = 0x20004000
PATH0_ADDR = 0x20000200
PATH1_ADDR = 0x20000220
LOG_ADDR = 0x20000400
INIT_ADDR = 0x20000600
FLUSH_ADDR = 0x20000800
TICK_ADDR = 0x20000A00
PLUT_GET_ADDR = 0x20000C00
PLUT_STATE_ADDR = 0x20009000
MOVFS_STRUCT_ADDR = 0x20009100
STACK_TOP = 0x20010000
RETURN_SENTINEL = 0x2000FE00


class FlightLogPresetTests(unittest.TestCase):
    def test_opt_in_preset_not_in_full(self):
        self.assertIn('flight-log', PRESETS)
        self.assertIn('flight-log', FEATURE_ORDER)
        self.assertNotIn('flight-log', FULL_FEATURES)
        self.assertEqual(resolve_presets('flight-log')[1], ['flight-log'])
        self.assertIn('flight-log', resolve_presets(['full', 'flight-log'])[1])
        self.assertNotIn('flight-log', resolve_presets('full')[1])


@unittest.skipUnless(HAS_UNICORN, 'unicorn not installed')
class FlightLogEmulationTests(unittest.TestCase):
    def setUp(self):
        self.mu = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
        # Map tail / stack RAM (0x20000000..0x20020000)
        self.mu.mem_map(0x20000000, 0x20000)
        # Map stock ROM region for stub hooks
        self.mu.mem_map(0x10190000, 0x20000)
        self.mu.mem_map(0x102C0000, 0x10000)
        self.mu.mem_map(0x10330000, 0x10000)
        # Map stock globals RAM (MS_CLOCK, UI_SERVICE_PHASE, VIEW_KIND, MOVFS_HOLDER)
        self.mu.mem_map(0xC1800000, 0x100000)

        # Initialize ring header + paths
        hdr = struct.pack('<4I', fl.MAGIC, fl.VERSION, fl.CAPACITY, fl.STRIDE) + bytes(fl.HEADER_BYTES - 16)
        self.mu.mem_write(RING_ADDR, hdr + bytes(fl.CAPACITY * fl.STRIDE))
        self.mu.mem_write(PATH0_ADDR, fl.PATH_0)
        self.mu.mem_write(PATH1_ADDR, fl.PATH_1)

        # Assemble flight-log routines
        self.mu.mem_write(LOG_ADDR, assemble(fl._log_asm(RING_ADDR), LOG_ADDR, fl.SIZES['flog_log']))
        self.mu.mem_write(INIT_ADDR, assemble(fl._init_asm(RING_ADDR, LOG_ADDR, 19), INIT_ADDR, fl.SIZES['flog_init']))
        self.mu.mem_write(FLUSH_ADDR, assemble(fl._flush_asm(RING_ADDR, PATH0_ADDR, PATH1_ADDR), FLUSH_ADDR, fl.SIZES['flog_flush']))
        self.mu.mem_write(TICK_ADDR, assemble(fl._tick_asm(RING_ADDR, LOG_ADDR, FLUSH_ADDR, PLUT_GET_ADDR), TICK_ADDR, fl.SIZES['flog_tick']))
        # Simple plut_get stub returning PLUT_STATE_ADDR
        self.mu.mem_write(PLUT_GET_ADDR, assemble(
            f'movw r0,#{PLUT_STATE_ADDR & 0xFFFF};movt r0,#{PLUT_STATE_ADDR >> 16};bx lr;',
            PLUT_GET_ADDR, 16,
        ))
        # Initialize stock globals
        self.set_clock(1000)
        self.mu.mem_write(fl.UI_SERVICE_PHASE, bytes([2]))
        self.mu.mem_write(fl.VIEW_KIND, bytes([0]))
        self.mu.mem_write(fl.MOVFS_HOLDER, struct.pack('<I', MOVFS_STRUCT_ADDR))
        self.mu.mem_write(MOVFS_STRUCT_ADDR, struct.pack('<I', 0))
        self.mu.mem_write(PLUT_STATE_ADDR, bytes(64))

        # Mock filesystem state
        self.fs_files = {}
        self.fs_paths = {}
        self.fs_open_fds = {}
        self.next_fd = 10
        self.fail_open = False
        self.fail_write = False
        self.fail_close = False

        # Place BX LR at every mocked stock address so Unicorn code hook can intercept cleanly
        for addr in (fl.MEMSET, fl.SET_PATH, fl.OPEN, fl.CLOSE, fl.FD_CLOSE, fl.FD_WRITE):
            self.mu.mem_write(addr, b'\x70\x47')  # bx lr

        self.mu.hook_add(UC_HOOK_CODE, self._hook_stubs)

    def _read_cstr(self, addr):
        buf = bytearray()
        while True:
            b = self.mu.mem_read(addr, 1)[0]
            if b == 0:
                break
            buf.append(b)
            addr += 1
        return buf.decode('ascii')

    def _hook_stubs(self, uc, address, size, user_data):
        if address == fl.MEMSET:
            dst = uc.reg_read(UC_ARM_REG_R0)
            n = uc.reg_read(UC_ARM_REG_R1)
            uc.mem_write(dst, bytes(n))
            uc.reg_write(UC_ARM_REG_R0, dst)
        elif address == fl.SET_PATH:
            obj = uc.reg_read(UC_ARM_REG_R0)
            path = self._read_cstr(uc.reg_read(UC_ARM_REG_R1))
            self.fs_paths[obj] = path
        elif address == fl.OPEN:
            obj = uc.reg_read(UC_ARM_REG_R0)
            if self.fail_open:
                uc.reg_write(UC_ARM_REG_R0, 0xDEAD)
            else:
                fd = self.next_fd
                self.next_fd += 1
                self.fs_open_fds[fd] = self.fs_paths.get(obj, '')
                uc.mem_write(obj + 8, struct.pack('<i', fd))
                uc.reg_write(UC_ARM_REG_R0, SUCCESS)
        elif address == fl.FD_WRITE:
            fd = uc.reg_read(UC_ARM_REG_R0)
            buf = uc.reg_read(UC_ARM_REG_R1)
            length = uc.reg_read(UC_ARM_REG_R2)
            out_ptr = uc.reg_read(UC_ARM_REG_R3)
            if self.fail_write:
                uc.mem_write(out_ptr, struct.pack('<I', 0))
                uc.reg_write(UC_ARM_REG_R0, 1)
            else:
                path = self.fs_open_fds[fd]
                self.fs_files[path] = bytes(uc.mem_read(buf, length))
                uc.mem_write(out_ptr, struct.pack('<I', length))
                uc.reg_write(UC_ARM_REG_R0, 0)
        elif address == fl.CLOSE:
            obj = uc.reg_read(UC_ARM_REG_R0)
            fd = struct.unpack('<i', uc.mem_read(obj + 8, 4))[0]
            self.fs_open_fds.pop(fd, None)
            uc.reg_write(UC_ARM_REG_R0, 0xDEAD if self.fail_close else SUCCESS)
        elif address == fl.FD_CLOSE:
            fd = uc.reg_read(UC_ARM_REG_R0)
            self.fs_open_fds.pop(fd, None)
            uc.reg_write(UC_ARM_REG_R0, 0)

    def set_clock(self, ms):
        self.mu.mem_write(fl.MS_CLOCK, struct.pack('<I', ms))

    def call(self, addr, r0=0, r1=0, r2=0, r3=0):
        self.mu.reg_write(UC_ARM_REG_SP, STACK_TOP)
        self.mu.reg_write(UC_ARM_REG_LR, RETURN_SENTINEL | 1)
        self.mu.reg_write(UC_ARM_REG_R0, r0)
        self.mu.reg_write(UC_ARM_REG_R1, r1)
        self.mu.reg_write(UC_ARM_REG_R2, r2)
        self.mu.reg_write(UC_ARM_REG_R3, r3)
        self.mu.emu_start(addr | 1, RETURN_SENTINEL, count=200000)
        return self.mu.reg_read(UC_ARM_REG_R0)

    def read_ring(self):
        return bytes(self.mu.mem_read(RING_ADDR, fl.RING_BYTES))

    def test_log_preserves_registers_and_tracks_active_mask(self):
        # Seed distinct values in r4..r12 and set NZCV flags (N=1, Z=0, C=1, V=0)
        for idx, reg in enumerate((UC_ARM_REG_R4, UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7,
                                   UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10, UC_ARM_REG_R11, UC_ARM_REG_R12)):
            self.mu.reg_write(reg, 0xA0000000 + idx)
        cpsr_before = (self.mu.reg_read(UC_ARM_REG_CPSR) & 0x0FFFFFFF) | 0xA0000000
        self.mu.reg_write(UC_ARM_REG_CPSR, cpsr_before)

        meta_en = fl.pack_meta(fl.EVT_LUT_HOOK, fl.FLAG_ENTER, fl.BIT_LUT_HOOK)
        self.call(LOG_ADDR, meta_en, 0x1111, 0x2222, 0x3333)

        # Verify r0..r12 and NZCV flags survived untouched
        self.assertEqual(self.mu.reg_read(UC_ARM_REG_R0), meta_en)
        self.assertEqual(self.mu.reg_read(UC_ARM_REG_R1), 0x1111)
        self.assertEqual(self.mu.reg_read(UC_ARM_REG_R2), 0x2222)
        self.assertEqual(self.mu.reg_read(UC_ARM_REG_R3), 0x3333)
        for idx, reg in enumerate((UC_ARM_REG_R4, UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7,
                                   UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10, UC_ARM_REG_R11, UC_ARM_REG_R12)):
            self.assertEqual(self.mu.reg_read(reg), 0xA0000000 + idx)
        self.assertEqual(self.mu.reg_read(UC_ARM_REG_CPSR) & 0xF0000000, 0xA0000000)

        # Verify active_mask bit 0 is set and record decoded cleanly
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[4], 1)  # write_seq
        self.assertEqual(hdr[11], 1 << fl.BIT_LUT_HOOK)  # active_mask

        # Now log EXIT and check bit clears
        meta_ex = fl.pack_meta(fl.EVT_LUT_HOOK, fl.FLAG_EXIT, fl.BIT_LUT_HOOK)
        self.set_clock(1250)
        self.call(LOG_ADDR, meta_ex, 0x1111, 1, 250)
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[4], 2)
        self.assertEqual(hdr[11], 0)

    def test_init_tick_pingpong_flush_and_safety_guards(self):
        # 1. Boot init logs BOOT_INIT and returns 1
        self.set_clock(1000)
        rc = self.call(INIT_ADDR, 0, 0xC2C70000, 0x5D000)
        self.assertEqual(rc, 1)

        # 2. First tick flushes immediately to WL-DBG0.BIN (since init backdated last_flush_ms)
        self.call(TICK_ADDR)
        self.assertIn('A:\\Z30\\WL-DBG0.BIN', self.fs_files)
        self.assertEqual(len(self.fs_files['A:\\Z30\\WL-DBG0.BIN']), fl.RING_BYTES)

        # 3. Simulate a hook getting STUCK (ENTER without EXIT) at t=1100
        self.set_clock(1100)
        self.call(LOG_ADDR, fl.pack_meta(fl.EVT_LUT_LOAD, fl.FLAG_ENTER, fl.BIT_LUT_LOAD), 2, 0x8A600000, 16)

        # 4. While video recording is active (MOVFS open=1), tick MUST NOT flush!
        self.mu.mem_write(MOVFS_STRUCT_ADDR, struct.pack('<I', 1))
        self.set_clock(1700)
        self.call(TICK_ADDR)
        self.assertNotIn('A:\\Z30\\WL-DBG1.BIN', self.fs_files)
        self.mu.mem_write(MOVFS_STRUCT_ADDR, struct.pack('<I', 0))

        # 5. While Photo LUT ST_BUSY == 1, tick MUST NOT flush!
        self.mu.mem_write(PLUT_STATE_ADDR + 52, struct.pack('<I', 1))
        self.set_clock(1750)
        self.call(TICK_ADDR)
        self.assertNotIn('A:\\Z30\\WL-DBG1.BIN', self.fs_files)
        self.mu.mem_write(PLUT_STATE_ADDR + 52, struct.pack('<I', 0))

        # 6. Once idle, tick flushes to WL-DBG1.BIN (ping-pong!) with active_mask showing stuck LUT_LOAD!
        self.set_clock(1800)
        self.call(TICK_ADDR)
        self.assertIn('A:\\Z30\\WL-DBG1.BIN', self.fs_files)

        # Verify parser decodes WL-DBG1.BIN and detects the stuck hook
        tmp = ROOT / 'build' / 'test_flight_dbg1.bin'
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_bytes(self.fs_files['A:\\Z30\\WL-DBG1.BIN'])
            parsed = reader.parse_file(tmp)
            self.assertEqual(parsed['header']['active_hooks'], ['LUT_LOAD'])
            self.assertEqual(len(parsed['unmatched_enters']), 1)
            self.assertEqual(parsed['unmatched_enters'][0]['event_name'], 'LUT_LOAD')
            # Also verify heartbeat fired because stuck interval is 500ms
            names = [r['event_name'] for r in parsed['records']]
            self.assertIn('BOOT_INIT', names)
            self.assertIn('HEARTBEAT', names)
        finally:
            if tmp.exists():
                tmp.unlink()

    def test_flush_error_releases_busy_and_records_stage(self):
        self.fail_open = True
        self.assertEqual(self.call(FLUSH_ADDR), 0)
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[7], 1)   # flush_errors
        self.assertEqual(hdr[14], 1)  # last_flush_rc = OPEN_FAIL
        self.assertEqual(hdr[15], 0)  # flush_busy cleared

        self.fail_open = False
        self.fail_write = True
        self.assertEqual(self.call(FLUSH_ADDR), 0)
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[7], 2)
        self.assertEqual(hdr[14], 2)  # WRITE_FAIL
        self.assertEqual(hdr[15], 0)

        self.fail_write = False
        self.fail_close = True
        self.assertEqual(self.call(FLUSH_ADDR), 0)
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[7], 3)
        self.assertEqual(hdr[14], 3)  # CLOSE_FAIL
        self.assertEqual(hdr[15], 0)

    def test_ring_buffer_wraparound(self):
        # Write 530 records into 510-slot ring and verify newest 510 survive cleanly
        for i in range(1, 531):
            self.set_clock(1000 + i)
            self.call(LOG_ADDR, fl.pack_meta(fl.EVT_IMENU_FLIP, fl.FLAG_INFO, fl.BIT_NONE), i & 3, i & 1, i)
        hdr = struct.unpack_from('<16I', self.read_ring(), 0)
        self.assertEqual(hdr[4], 530)
        seqs = []
        raw = self.read_ring()
        for slot in range(fl.CAPACITY):
            seq = struct.unpack_from('<I', raw, fl.HEADER_BYTES + slot * fl.STRIDE)[0]
            seqs.append(seq)
        seqs.sort()
        self.assertEqual(seqs[0], 21)
        self.assertEqual(seqs[-1], 530)


if __name__ == '__main__':
    unittest.main()
