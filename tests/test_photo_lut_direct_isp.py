"""Unicorn ARMv7 tests for 512-byte Direct-ISP Photo LUT mode (MIPU_FLAG_DIRECT_ISP)."""
import struct
import unittest

from z30_extensions.assembly import assemble
from z30_extensions.features.photo import photo_lut as pl
from z30_extensions.host import photo_lut as hl

try:
    from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_HOOK_CODE
    from unicorn.arm_const import (
        UC_ARM_REG_CPSR,
        UC_ARM_REG_LR,
        UC_ARM_REG_PC,
        UC_ARM_REG_R0,
        UC_ARM_REG_R1,
        UC_ARM_REG_R2,
        UC_ARM_REG_R3,
        UC_ARM_REG_SP,
    )
except ImportError:  # pragma: no cover
    Uc = None

CORE = 0x20000000
MIPU_HOOK = 0x20018000
GET_FN = 0x20017F00
ENSURE = 0x20017E00
HDR_BUF = 0x20003000
MIPU_BUF = 0x20004000
CACHE = 0x20005000
STATE = 0x20007000
OFF_STR = 0x20008000
EMPTY_STR = 0x20008020
FONT = 0x20009000
HUD_STATE = 0x2000B000
STOCK_SNAP = 0x2000C000
BITMAP = 0x2000E000
PALETTE = 0x20012000
BANKS = 0x20012100
PARAM = 0x20040000
HANDLE = 0x20050000
STOP = 0x20060000
STACK = 0x2007F000


def _make_mipu_payload(direct_isp=True):
    flags = hl.MIPU_FLAG_VALID | (hl.MIPU_FLAG_DIRECT_ISP if direct_isp else 0)
    mp01 = hl.pack_mipu_block(dict(
        flags=flags,
        cmat=[1124, -50, -50, 0, 1024, 0, 0, 0, 1024],
        tone_r=[min(4095, i * 256) for i in range(17)],
        tone_g=[min(4095, i * 256) for i in range(17)],
        tone_b=[min(4095, i * 256) for i in range(17)],
        y2c=[1024, 1024, 1536, 1024, 1024],
    ))
    hs01 = hl.pack_hs01_block(dict(flags=hl.HSL_FLAG_VALID, sectors=[(320, 32, 16, -8)] * 32))
    return mp01 + hs01


@unittest.skipUnless(Uc, 'needs unicorn')
class DirectIspMipuTest(unittest.TestCase):
    def _setup_mipu_vm(self):
        uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
        uc.mem_map(0x100C0000, 0x00070000)
        uc.mem_map(0x20000000, 0x00080000)
        uc.mem_write(MIPU_HOOK, assemble(pl._mipu_hook_asm(GET_FN, 0, MIPU_BUF, STOCK_SNAP), MIPU_HOOK, pl.MIPU_HOOK_BYTES))
        uc.mem_write(pl.MIPU_APPLY_RESUME, assemble('movs r0,#0;pop.w {r4-r8,pc};', pl.MIPU_APPLY_RESUME, 16))
        uc.mem_write(GET_FN, assemble(f'movw r0,#{STATE & 0xffff};movt r0,#{STATE >> 16};bx lr;', GET_FN, 16))
        for stub in (pl.MIPU_WRITE_CMAT, pl.MIPU_WRITE_TONE, pl.MIPU_WRITE_Y2C, pl.MIPU_WRITE_HSL):
            uc.mem_write(stub, assemble('movs r0,#0;bx lr;', stub, 8))

        writes = {'cmat': [], 'tone': [], 'y2c': {}, 'hsl': {}}

        def on_code(u, addr, size, _):
            if addr == pl.MIPU_WRITE_CMAT:
                ptr = u.reg_read(UC_ARM_REG_R1)
                writes['cmat'].append(struct.unpack('<10h', bytes(u.mem_read(ptr, 20))))
            elif addr == pl.MIPU_WRITE_TONE:
                bank, ch, ptr = u.reg_read(UC_ARM_REG_R1), u.reg_read(UC_ARM_REG_R2), u.reg_read(UC_ARM_REG_R3)
                writes['tone'].append((bank, ch, struct.unpack('<205H', bytes(u.mem_read(ptr, 410)))))
            elif addr == pl.MIPU_WRITE_Y2C:
                bank, kind, ptr = u.reg_read(UC_ARM_REG_R1), u.reg_read(UC_ARM_REG_R2), u.reg_read(UC_ARM_REG_R3)
                writes['y2c'][(bank, kind)] = struct.unpack('<257H', bytes(u.mem_read(ptr, 514)))
            elif addr == pl.MIPU_WRITE_HSL:
                slot_idx, ptr = u.reg_read(UC_ARM_REG_R1), u.reg_read(UC_ARM_REG_R2)
                writes['hsl'][slot_idx] = struct.unpack('<32h', bytes(u.mem_read(ptr, 64)))

        uc.hook_add(UC_HOOK_CODE, on_code, begin=0x1011D800, end=0x1011DE00)

        # Populate a full stock param_struct (CMAT + TONE + Y2C + 12 HSL)
        cmat_addr = PARAM + 0x100
        y2c_ptrs = PARAM + 0x200
        y2c_b0 = PARAM + 0x300
        hsl_ptrs = PARAM + 0x600
        hsl_data = PARAM + 0x700
        tone_ptrs = PARAM + 0xB00
        tone_data = PARAM + 0xC00

        stock_cmat = (1024, 0, 0, 0, 1024, 0, 0, 0, 1024, 0)
        uc.mem_write(cmat_addr, struct.pack('<10h', *stock_cmat))
        uc.mem_write(PARAM + 0x54, struct.pack('<I', cmat_addr))

        tone_ramp = [int(round(i * 4095 / 204)) for i in range(205)] + [0]
        t_addrs = []
        for s in range(6):
            a = tone_data + s * 412
            uc.mem_write(a, struct.pack('<206H', *tone_ramp))
            t_addrs.append(a)
        uc.mem_write(tone_ptrs, struct.pack('<6I', *t_addrs))
        uc.mem_write(PARAM + 0x5C, struct.pack('<I', tone_ptrs))

        uc.mem_write(y2c_b0, struct.pack('<258H', *([6000] * 257 + [0])))
        uc.mem_write(y2c_ptrs, struct.pack('<4I', 0, 0, y2c_b0, 0))
        uc.mem_write(PARAM + 0x78, struct.pack('<I', y2c_ptrs))

        stock_hsl = (256, 0, 0, 256, 0, 0)
        h_addrs = []
        for s in range(12):
            a = hsl_data + s * 64
            uc.mem_write(a, struct.pack('<32h', *([stock_hsl[s // 2]] * 32)))
            h_addrs.append(a)
        uc.mem_write(hsl_ptrs, struct.pack('<12I', *h_addrs))
        uc.mem_write(PARAM + 0x68, struct.pack('<I', hsl_ptrs))
        return uc, writes

    def _run_mipu(self, uc, lr, inst=0, dual_flag=0):
        uc.mem_write(HANDLE + 4, struct.pack('<I', inst))
        uc.mem_write(PARAM + 0xCC, struct.pack('<I', dual_flag))
        uc.reg_write(UC_ARM_REG_CPSR, 0x30)
        uc.reg_write(UC_ARM_REG_SP, STACK)
        uc.reg_write(UC_ARM_REG_R0, HANDLE)
        uc.reg_write(UC_ARM_REG_R1, PARAM)
        uc.reg_write(UC_ARM_REG_LR, lr)
        uc.emu_start(MIPU_HOOK | 1, lr & ~1)
        self.assertEqual(uc.reg_read(UC_ARM_REG_SP), STACK)
        self.assertEqual(uc.reg_read(UC_ARM_REG_R0), 0)

    def test_still_capture_passes_through_untouched_for_normal_64m_lut(self):
        uc, writes = self._setup_mipu_vm()
        uc.mem_write(MIPU_BUF, _make_mipu_payload(direct_isp=False))
        uc.mem_write(STATE, struct.pack('<I', 1))
        for site in pl.MIPU_STILL_RETURN_SITES:
            self._run_mipu(uc, site, inst=0, dual_flag=0)
        self.assertEqual(writes['cmat'], [])
        self.assertEqual(writes['tone'], [])
        self.assertEqual(writes['y2c'], {})
        self.assertEqual(writes['hsl'], {})

    def test_still_capture_direct_isp_applies_full_strength_without_touching_lv_snap(self):
        uc, writes = self._setup_mipu_vm()
        uc.mem_write(MIPU_BUF, _make_mipu_payload(direct_isp=True))
        uc.mem_write(STATE, struct.pack('<I', 1))
        uc.mem_write(STATE + pl.ST_STRENGTH, struct.pack('<I', 0))  # 100%
        # Sentinel pattern in LV stock_snap: still capture must NOT modify any byte of it!
        snap_before = bytes([0x5A] * (2 * pl.STOCK_SNAP_BYTES))
        uc.mem_write(STOCK_SNAP, snap_before)

        # Dual-pipe still MIPU0 (0x100C9B72+5) with [param+0xCC]=1 -> full overlay!
        self._run_mipu(uc, pl.MIPU_STILL_RETURN_SITES[1], inst=0, dual_flag=1)
        self.assertEqual(bytes(uc.mem_read(STOCK_SNAP, len(snap_before))), snap_before)
        # Full 100% CMAT (no 50% preview mix!)
        self.assertEqual(writes['cmat'], [(1124, -50, -50, 0, 1024, 0, 0, 0, 1024, 0)])
        self.assertEqual(len(writes['tone']), 6)
        # Full 1.00x Y2C (no 0.85x preview trim!): 1536/1024 * 6000 = 9000!
        self.assertEqual(writes['y2c'][(0, 1)][0], 6000)
        self.assertEqual(writes['y2c'][(0, 1)][128], 9000)
        # Full 100% HS01: (320, 32, -32, 320, 16, -8)
        self.assertEqual(writes['hsl'][0][0], 320)
        self.assertEqual(writes['hsl'][2][0], 32)
        self.assertEqual(writes['hsl'][8][0], 16)
        self.assertEqual(writes['hsl'][10][0], -8)

        # Dual-pipe still MIPU1 (0x100C9B88+5) with inst=1 & dual_flag=1 -> cleanly skipped!
        writes['cmat'].clear(); writes['tone'].clear(); writes['y2c'].clear(); writes['hsl'].clear()
        self._run_mipu(uc, pl.MIPU_STILL_RETURN_SITES[2], inst=1, dual_flag=1)
        self.assertEqual(writes['cmat'], [])
        self.assertEqual(writes['hsl'], {})

        # Live View with Direct-ISP also uses full 100% + 1.00x chroma so LV == Still 1:1!
        uc.mem_write(STOCK_SNAP, bytes(2 * pl.STOCK_SNAP_BYTES))
        uc.mem_write(STOCK_SNAP + pl.SNAP_GEN, struct.pack('<I', 1))
        self._run_mipu(uc, pl.MIPU_LV_RETURN_SITES[3], inst=0, dual_flag=0)
        self.assertEqual(writes['cmat'], [(1124, -50, -50, 0, 1024, 0, 0, 0, 1024, 0)])
        self.assertEqual(writes['y2c'][(0, 1)][128], 9000)
        self.assertEqual(writes['hsl'][0][0], 320)

    def test_photo_lut_hook_skips_cpu_lut_and_releases_old_pool_for_direct_isp(self):
        uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
        uc.mem_map(0x10000000, 0x01000000)
        uc.mem_map(0x20000000, 0x00080000)
        core = pl.build_core(
            CORE, GET_FN, 0, BITMAP, PALETTE, BANKS, MIPU_BUF,
            CACHE, HDR_BUF, OFF_STR, EMPTY_STR, FONT, HUD_STATE,
            ENSURE, GET_FN, is_card=True, stock_snap=STOCK_SNAP,
        )
        uc.mem_write(CORE, core)
        uc.mem_write(MIPU_BUF, _make_mipu_payload(direct_isp=True))
        # Active slot = 1, holding a stale 64 MiB pool lease (wrapper=0x12345678, pool_idx=3)
        uc.mem_write(STATE + pl.ST_SLOT, struct.pack('<I', 1))
        uc.mem_write(STATE + pl.ST_WRAPPER, struct.pack('<I', 0x12345678))
        uc.mem_write(STATE + pl.ST_TABLE, struct.pack('<I', 0x90000000))
        uc.mem_write(STATE + pl.ST_POOL_IDX, struct.pack('<I', 3))

        events = []

        def ret(val):
            uc.reg_write(UC_ARM_REG_R0, val & 0xFFFFFFFF)
            uc.reg_write(UC_ARM_REG_PC, uc.reg_read(UC_ARM_REG_LR))

        def hook(u, addr, size, _):
            if addr == STOP:
                u.emu_stop()
            elif addr == GET_FN:
                ret(STATE)
            elif addr == pl.POOL_FREE:
                events.append(('pool_free', u.reg_read(UC_ARM_REG_R0), u.reg_read(UC_ARM_REG_R1)))
                ret(0)
            elif addr in (pl.POOL_ALLOC, pl.FS_OPEN):
                events.append(('unexpected', hex(addr)))
                ret(0xFFFFFFFF)

        uc.hook_add(UC_HOOK_CODE, hook)
        uc.reg_write(UC_ARM_REG_CPSR, 0x30)
        uc.reg_write(UC_ARM_REG_SP, STACK)
        uc.reg_write(UC_ARM_REG_R0, 0)              # args
        uc.reg_write(UC_ARM_REG_R1, 0)              # ctx
        uc.reg_write(UC_ARM_REG_R2, pl.SITE_MAIN)   # site
        uc.reg_write(UC_ARM_REG_LR, STOP | 1)
        uc.emu_start((CORE + pl.ENTRY_HOOK) | 1, STOP, count=50000)

        self.assertEqual(uc.reg_read(UC_ARM_REG_SP), STACK)
        # Released stale 64 MiB pool lease, never called POOL_ALLOC or FS_OPEN!
        self.assertEqual(events, [('pool_free', 0x12345678, 3)])
        self.assertEqual(struct.unpack('<I', bytes(uc.mem_read(STATE + pl.ST_WRAPPER, 4)))[0], 0)
        self.assertEqual(struct.unpack('<I', bytes(uc.mem_read(STATE + pl.ST_CALLS, 4)))[0], 0)


if __name__ == '__main__':
    unittest.main()
