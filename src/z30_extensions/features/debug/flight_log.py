# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# See licenses/Wonder-Lantern.txt and THIRD_PARTY_NOTICES.md.
"""Black-box flight recorder (flight-log): lock-free RAM ring + idle ping-pong SD flush.

Designed for diagnosing camera freezes / deadlocks on Nikon Z30 C 1.20 card builds:
  - Hooks record ENTER/EXIT breadcrumbs into a 16 KiB RAM ring buffer with zero SD I/O,
    zero OS locks, bounded ldrex/strex retries, and full register + APSR preservation.
  - A live 32-bit `active_mask` tracks which hooks are currently entered and not yet exited.
  - The stock 50 ms IMU task runs `flog_tick`, which emits periodic heartbeats and flushes
    the 16 KiB ring buffer alternately to A:\\Z30\\WL-DBG0.BIN and A:\\Z30\\WL-DBG1.BIN
    only when the UI service is up and the camera is neither recording video nor busy
    inside Photo LUT.
  - If a UI or capture hook deadlocks while the IMU task still ticks, the missing EXIT
    and non-zero `active_mask` are flushed to SD within ~500 ms so they survive a battery pull.
"""
import struct

from ...assembly import assemble, constant as c, invoke as n, jump
from ..menu.layout import SUCCESS
from ..modules import imu_hook

MAGIC = 0x314C4657  # 'WFL1'
VERSION = 1
HEADER_BYTES = 64
CAPACITY = 510
STRIDE = 32
RING_BYTES = HEADER_BYTES + CAPACITY * STRIDE  # 16,384 bytes (16 KiB)

# Header word offsets inside the 64-byte header
H_MAGIC = 0x00
H_VERSION = 0x04
H_CAPACITY = 0x08
H_STRIDE = 0x0C
H_WRITE_SEQ = 0x10
H_FLUSHED_SEQ = 0x14
H_FLUSH_COUNT = 0x18
H_FLUSH_ERR = 0x1C
H_LAST_FLUSH_MS = 0x20
H_LAST_HB_MS = 0x24
H_BOOT_MS = 0x28
H_ACTIVE_MASK = 0x2C
H_TICK_COUNT = 0x30
H_DROPPED = 0x34
H_LAST_FLUSH_RC = 0x38
H_FLUSH_BUSY = 0x3C

# Record flags
FLAG_INFO = 0
FLAG_ENTER = 1
FLAG_EXIT = 2
FLAG_ERR = 3

# Event IDs and active_mask bit assignments (bit 0xFF = stateless INFO event)
EVT_BOOT_INIT = 0x0001
EVT_HEARTBEAT = 0x0002
EVT_LUT_HOOK = 0x0010       # bit 0
EVT_LUT_LOAD = 0x0011       # bit 1
EVT_LUT_REL = 0x0012        # bit 2
EVT_LUT_TEARDOWN = 0x0013   # bit 3
EVT_CAP_GATE = 0x0014       # bit 4
EVT_MENU_ENSURE = 0x0020    # bit 5
EVT_MENU_OPEN = 0x0021      # bit 6
EVT_MENU_ACTION = 0x0022    # bit 7
EVT_CFG_READ = 0x0023       # bit 8
EVT_CFG_WRITE = 0x0024      # bit 9
EVT_IMENU_FLIP = 0x0030     # stateless (info)
EVT_IMENU_STEP = 0x0031     # bit 10
EVT_SOUND_TRIG = 0x0040     # bit 11
EVT_GYRO_AUTO = 0x0050      # bit 12
EVT_ASPECT_SEL = 0x0060     # bit 13

BIT_NONE = 0xFF
BIT_LUT_HOOK = 0
BIT_LUT_LOAD = 1
BIT_LUT_REL = 2
BIT_LUT_TEARDOWN = 3
BIT_CAP_GATE = 4
BIT_MENU_ENSURE = 5
BIT_MENU_OPEN = 6
BIT_MENU_ACTION = 7
BIT_CFG_READ = 8
BIT_CFG_WRITE = 9
BIT_IMENU_STEP = 10
BIT_SOUND_TRIG = 11
BIT_GYRO_AUTO = 12
BIT_ASPECT_SEL = 13

EVENT_NAMES = {
    EVT_BOOT_INIT: 'BOOT_INIT',
    EVT_HEARTBEAT: 'HEARTBEAT',
    EVT_LUT_HOOK: 'LUT_HOOK',
    EVT_LUT_LOAD: 'LUT_LOAD',
    EVT_LUT_REL: 'LUT_REL',
    EVT_LUT_TEARDOWN: 'LUT_TEARDOWN',
    EVT_CAP_GATE: 'CAP_GATE',
    EVT_MENU_ENSURE: 'MENU_ENSURE',
    EVT_MENU_OPEN: 'MENU_OPEN',
    EVT_MENU_ACTION: 'MENU_ACTION',
    EVT_CFG_READ: 'CFG_READ',
    EVT_CFG_WRITE: 'CFG_WRITE',
    EVT_IMENU_FLIP: 'IMENU_FLIP',
    EVT_IMENU_STEP: 'IMENU_STEP',
    EVT_SOUND_TRIG: 'SOUND_TRIG',
    EVT_GYRO_AUTO: 'GYRO_AUTO',
    EVT_ASPECT_SEL: 'ASPECT_SEL',
}

BIT_NAMES = {
    BIT_LUT_HOOK: 'LUT_HOOK',
    BIT_LUT_LOAD: 'LUT_LOAD',
    BIT_LUT_REL: 'LUT_REL',
    BIT_LUT_TEARDOWN: 'LUT_TEARDOWN',
    BIT_CAP_GATE: 'CAP_GATE',
    BIT_MENU_ENSURE: 'MENU_ENSURE',
    BIT_MENU_OPEN: 'MENU_OPEN',
    BIT_MENU_ACTION: 'MENU_ACTION',
    BIT_CFG_READ: 'CFG_READ',
    BIT_CFG_WRITE: 'CFG_WRITE',
    BIT_IMENU_STEP: 'IMENU_STEP',
    BIT_SOUND_TRIG: 'SOUND_TRIG',
    BIT_GYRO_AUTO: 'GYRO_AUTO',
    BIT_ASPECT_SEL: 'ASPECT_SEL',
}

# Stock Z30 C 1.20 addresses (all verified in card/loader.py, ready_banner.py, imu_embedding.py)
MS_CLOCK = 0xC18EB098
UI_SERVICE_PHASE = 0xC181F6FC
VIEW_KIND = 0xC18292AC
MOVFS_HOLDER = 0xC1810EE4
MEMSET = 0x10199C40
SET_PATH = 0x1033829E
OPEN = 0x103382A2
CLOSE = 0x1033832E
FD_CLOSE = 0x102C89EE
FD_WRITE = 0x102C8A6A
CREATE = 0x301

FLUSH_MIN_MS = 500
HB_IDLE_MS = 3000
HB_STUCK_MS = 500

PATH_0 = b'A:\\Z30\\WL-DBG0.BIN\0'
PATH_1 = b'A:\\Z30\\WL-DBG1.BIN\0'

SIZES = dict(
    flog_log=352,
    flog_init=128,
    flog_flush=384,
    flog_tick=384,
)


def pack_meta(event_id, flags=FLAG_INFO, bit=BIT_NONE):
    return ((bit & 0xFF) << 24) | ((flags & 0xFF) << 16) | (event_id & 0xFFFF)


def enabled(plan):
    return 'flight_log' in plan.features


def log_addr(plan):
    info = plan.features.get('flight_log')
    return int(info['log'], 16) & ~1 if info else None


def emit(plan, event_id, flags=FLAG_INFO, bit=BIT_NONE, setup=''):
    """Return Thumb-2 assembly that calls flog_log while preserving r0-r3 and APSR.

    `setup` may load r1 (arg0), r2 (arg1), r3 (arg2); saved original r0..r3 are at
    [sp, #0], [sp, #4], [sp, #8], [sp, #12] during `setup`.
    Returns '' when flight-log is not enabled on `plan`.
    """
    addr = log_addr(plan)
    if addr is None:
        return ''
    meta = pack_meta(event_id, flags, bit)
    return (
        'push {r0-r3};'
        'movs r1,#0;movs r2,#0;movs r3,#0;'
        f'{setup}'
        f'{c("r0", meta)}'
        f'{n(addr)}'
        'pop {r0-r3};'
    )


def prepare(plan):
    """Allocate the 16 KiB ring buffer and reserve function slots before other features build."""
    if not getattr(plan, 'card', False):
        raise ValueError('flight-log requires a card build (--card)')
    init_hdr = struct.pack('<4I', MAGIC, VERSION, CAPACITY, STRIDE) + bytes(HEADER_BYTES - 16)
    ring = plan.alloc(init_hdr + bytes(CAPACITY * STRIDE))
    path0 = plan.alloc(PATH_0)
    path1 = plan.alloc(PATH_1)
    f = {name: plan.alloc(bytes(size)) for name, size in SIZES.items()}
    plan.features['flight_log'] = dict(
        ring=hex(ring),
        ring_bytes=RING_BYTES,
        capacity=CAPACITY,
        stride=STRIDE,
        magic=hex(MAGIC),
        version=VERSION,
        files=[PATH_0[:-1].decode(), PATH_1[:-1].decode()],
        paths=dict(p0=path0, p1=path1),
        f=f,
        log=hex(f['flog_log'] | 1),
        init=hex(f['flog_init'] | 1),
        flush=hex(f['flog_flush'] | 1),
        tick=hex(f['flog_tick'] | 1),
        imu_hooked=False,
    )
    return plan.features['flight_log']


def _log_asm(ring):
    """flog_log(r0=meta, r1=arg0, r2=arg1, r3=arg2) -- preserves r0-r12 and APSR."""
    return f'''
        push {{r0-r3,r4-r11,r12,lr}};
        mrs r4,apsr; push {{r4,r5}};
        mov r4,r0; mov r5,r1; mov r6,r2; mov r7,r3;
        {c('r8', ring)}
        lsrs r0,r4,#24; cmp r0,#32; bhs mask_read;
        ubfx r1,r4,#16,#8; movs r2,#1; lsl.w r2,r2,r0;
        add r9,r8,#{H_ACTIVE_MASK};
        cmp r1,#{FLAG_ENTER}; beq mask_set;
        cmp r1,#{FLAG_EXIT}; bne mask_read;
        movs r3,#8;
        mclr: ldrex r10,[r9]; bic r10,r10,r2; strex r11,r10,[r9];
        cmp r11,#0; beq mask_done; subs r3,#1; bne mclr; clrex; b mask_read;
        mask_set: movs r3,#8;
        mset: ldrex r10,[r9]; orr r10,r10,r2; strex r11,r10,[r9];
        cmp r11,#0; beq mask_done; subs r3,#1; bne mset; clrex;
        mask_read: ldr r10,[r8,#{H_ACTIVE_MASK}];
        mask_done: dmb ish;
        add r9,r8,#{H_WRITE_SEQ}; movs r3,#8;
        seq_try: ldrex r11,[r9]; adds r11,r11,#1; strex r12,r11,[r9];
        cmp r12,#0; beq seq_ok; subs r3,#1; bne seq_try; clrex;
        ldr r0,[r8,#{H_DROPPED}]; adds r0,#1; str r0,[r8,#{H_DROPPED}]; b out;
        seq_ok: subs r0,r11,#1; movw r1,#{CAPACITY};
        udiv r2,r0,r1; mls r0,r2,r1,r0;
        lsls r0,r0,#5; add r9,r8,#{HEADER_BYTES}; add r9,r9,r0;
        movs r0,#0; str r0,[r9,#0];
        {c('r0', MS_CLOCK)} ldr r0,[r0]; str r0,[r9,#4];
        strh r4,[r9,#8];
        ubfx r0,r4,#16,#8; strb r0,[r9,#10];
        {c('r0', UI_SERVICE_PHASE)} ldrb r0,[r0]; and r0,r0,#15;
        {c('r1', VIEW_KIND)} ldrb r1,[r1]; lsls r1,r1,#4; orr r0,r0,r1; strb r0,[r9,#11];
        ldr r0,[sp,#60]; str r0,[r9,#12];
        str r5,[r9,#16]; str r6,[r9,#20]; str r7,[r9,#24]; str r10,[r9,#28];
        dmb ish; str r11,[r9,#0]; dmb ish;
        out: pop {{r4,r5}}; msr apsr_nzcvq,r4;
        pop {{r0-r3,r4-r11,r12,pc}};
    '''


def _init_asm(ring, log_fn, feature_count):
    """flog_init(r0=info, r1=tail_base, r2=tail_size) -> 1 (card loader on_load)."""
    meta = pack_meta(EVT_BOOT_INIT, FLAG_INFO, BIT_NONE)
    return f'''
        push {{r4-r6,lr}};
        mov r4,r1; mov r5,r2;
        {c('r6', ring)}
        {c('r0', MS_CLOCK)} ldr r0,[r0];
        str r0,[r6,#{H_BOOT_MS}];
        str r0,[r6,#{H_LAST_HB_MS}];
        {c('r1', FLUSH_MIN_MS)} subs r0,r0,r1;
        str r0,[r6,#{H_LAST_FLUSH_MS}];
        {c('r0', meta)} mov r1,r4; mov r2,r5; {c('r3', feature_count)}
        {n(log_fn)}
        movs r0,#1; pop {{r4-r6,pc}};
    '''


def _flush_asm(ring, path0, path1):
    """flog_flush() -> 1 on success, 0 on skip/failure. Must run from safe task (IMU)."""
    return f'''
        push {{r4-r8,lr}}; sub sp,#64;
        {c('r4', ring)}
        add r0,r4,#{H_FLUSH_BUSY};
        ldrex r1,[r0]; cmp r1,#0; bne busy_clrex;
        movs r2,#1; strex r3,r2,[r0]; cmp r3,#0; bne skip;
        dmb ish;
        ldr r5,[r4,#{H_WRITE_SEQ}];
        ldr r6,[r4,#{H_FLUSH_COUNT}];
        {c('r7', path0)} tst r6,#1; beq path_ok; {c('r7', path1)}
        path_ok:
        mov r0,sp; movs r1,#48; {n(MEMSET)}
        mvn r0,#0; str r0,[sp,#8];
        mov r0,sp; mov r1,r7; {n(SET_PATH)}
        mov r0,sp; {c('r1', CREATE)} movs r2,#0; {n(OPEN)}
        {c('r1', SUCCESS)} cmp r0,r1; bne err_open;
        movs r0,#0; str r0,[sp,#48];
        ldr r0,[sp,#8]; mov r1,r4; {c('r2', RING_BYTES)} add r3,sp,#48;
        {n(FD_WRITE)} mov r7,r0; ldr r8,[sp,#48];
        mov r0,sp; {n(CLOSE)} {c('r1', SUCCESS)} cmp r0,r1; bne err_close;
        cmp r7,#0; bne err_write;
        {c('r1', RING_BYTES)} cmp r8,r1; bne err_write;
        str r5,[r4,#{H_FLUSHED_SEQ}];
        adds r6,#1; str r6,[r4,#{H_FLUSH_COUNT}];
        movs r0,#0; str r0,[r4,#{H_LAST_FLUSH_RC}];
        {c('r0', MS_CLOCK)} ldr r0,[r0]; str r0,[r4,#{H_LAST_FLUSH_MS}];
        movs r0,#1; b release;
        err_open: ldr r0,[sp,#8]; cmp r0,#0; blt open_closed; {n(FD_CLOSE)}
        open_closed: movs r7,#1; b record_err;
        err_write: movs r7,#2; b record_err;
        err_close: movs r7,#3;
        record_err:
        ldr r0,[r4,#{H_FLUSH_ERR}]; adds r0,#1; str r0,[r4,#{H_FLUSH_ERR}];
        str r7,[r4,#{H_LAST_FLUSH_RC}];
        {c('r0', MS_CLOCK)} ldr r0,[r0]; str r0,[r4,#{H_LAST_FLUSH_MS}];
        movs r0,#0;
        release: dmb ish; movs r1,#0; str r1,[r4,#{H_FLUSH_BUSY}]; b done;
        busy_clrex: clrex;
        skip: movs r0,#0;
        done: add sp,#64; pop {{r4-r8,pc}};
    '''


def _tick_asm(ring, log_fn, flush_fn, plut_get=None):
    """flog_tick(): called every IMU period (~50 ms). Preserves r0-r3."""
    hb_meta = pack_meta(EVT_HEARTBEAT, FLAG_INFO, BIT_NONE)
    plut_read = ''
    plut_busy_guard = ''
    if plut_get is not None:
        # Read Photo LUT state: r3 = (slot<<16) | (busy<<8) | code
        plut_read = f'''
            {n(plut_get)} cmp r0,#0; beq no_plut;
            ldr r1,[r0,#0]; lsls r1,r1,#16;
            ldr r2,[r0,#52]; and r2,r2,#0xff; orr r1,r1,r2,lsl #8;
            ldr r2,[r0,#24]; and r2,r2,#0xff; orr r3,r1,r2; b plut_done;
            no_plut: movs r3,#0;
            plut_done:
        '''
        plut_busy_guard = f'''
            {n(plut_get)} cmp r0,#0; beq check_flush;
            ldr r1,[r0,#52]; cmp r1,#0; bne done;
        '''
    else:
        plut_read = 'movs r3,#0;'
    return f'''
        push {{r0-r3,r4-r8,lr}};
        {c('r4', ring)}
        ldr r5,[r4,#{H_TICK_COUNT}]; adds r5,#1; str r5,[r4,#{H_TICK_COUNT}];
        {c('r0', UI_SERVICE_PHASE)} ldrb r0,[r0]; cmp r0,#0; beq done;
        {c('r0', MS_CLOCK)} ldr r6,[r0];
        ldr r7,[r4,#{H_ACTIVE_MASK}];
        {c('r1', HB_IDLE_MS)} cmp r7,#0; beq hb_chk; {c('r1', HB_STUCK_MS)}
        hb_chk: ldr r0,[r4,#{H_LAST_HB_MS}]; subs r0,r6,r0; cmp r0,r1; blo flush_chk;
        str r6,[r4,#{H_LAST_HB_MS}];
        {c('r0', MOVFS_HOLDER)} ldr r0,[r0]; movs r8,#0; cmp r0,#0; beq hb_plut; ldr r8,[r0];
        hb_plut: {plut_read}
        {c('r0', hb_meta)} mov r1,r5; mov r2,r8; {n(log_fn)}
        flush_chk:
        ldr r0,[r4,#{H_WRITE_SEQ}]; ldr r1,[r4,#{H_FLUSHED_SEQ}]; cmp r0,r1; beq done;
        ldr r0,[r4,#{H_LAST_FLUSH_MS}]; subs r0,r6,r0; {c('r1', FLUSH_MIN_MS)} cmp r0,r1; blo done;
        {c('r0', MOVFS_HOLDER)} ldr r0,[r0]; cmp r0,#0; beq lut_guard;
        ldr r0,[r0]; cmp r0,#0; bne done;
        lut_guard: {plut_busy_guard}
        check_flush: {n(flush_fn)}
        done: pop {{r0-r3,r4-r8,pc}};
    '''


def finalize(plan, feature_count=0):
    """Assemble flight-log routines, register on_load, and hook IMU tick if unclaimed."""
    info = plan.features.get('flight_log')
    if not info:
        return
    f = info.pop('f')
    paths = info.pop('paths')
    ring = int(info['ring'], 16)
    plut_ctrl = plan.features.get('photo_lut_control')
    plut_get = int(plut_ctrl['functions']['plut_get'], 16) & ~1 if plut_ctrl else None

    plan.put(f['flog_log'], assemble(_log_asm(ring), f['flog_log'], SIZES['flog_log']))
    plan.put(f['flog_init'], assemble(_init_asm(ring, f['flog_log'], feature_count), f['flog_init'], SIZES['flog_init']))
    plan.put(f['flog_flush'], assemble(_flush_asm(ring, paths['p0'], paths['p1']), f['flog_flush'], SIZES['flog_flush']))
    plan.put(f['flog_tick'], assemble(_tick_asm(ring, f['flog_log'], f['flog_flush'], plut_get), f['flog_tick'], SIZES['flog_tick']))

    plan.on_load(f['flog_init'])

    # If neither gyro-evr nor imu-embedding claimed the IMU site, install a minimal IMU tick stub.
    if not info['imu_hooked']:
        stub = plan.alloc(bytes(72))
        plan.put(stub, assemble(f'''
            push {{r4,r5}};
            ldr.w r12,={imu_hook.ACCEL_READ | 1}; blx r12; mov r4,r0;
            {n(f['flog_tick'])}
            mov r0,r4; pop {{r4,r5}};
            cmp r0,#1; bne failed;
            ldr.w pc,={imu_hook.SUCCESS | 1};
            failed: ldr.w pc,={imu_hook.FAILURE | 1};
        ''', stub, 72))
        plan.edit(imu_hook.SITE, jump(imu_hook.SITE, stub, 8), 'flight-log IMU tick', expected=imu_hook.STOCK)
        info['imu_hooked'] = True
        info['imu_owner'] = 'flight-log'
    info['plut_busy_guard'] = plut_get is not None
    info['events'] = {hex(k): v for k, v in EVENT_NAMES.items()}
