# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# See licenses/Wonder-Lantern.txt and THIRD_PARTY_NOTICES.md.
"""Decode Z30/WL-DBG0.BIN and WL-DBG1.BIN black-box flight-recorder logs.

Usage:
    python tools/read_flight_log.py I:\\Z30
    python tools/read_flight_log.py path/to/WL-DBG0.BIN [--last 80] [--json]
"""
import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from z30_extensions.features.debug import flight_log as fl

FLAG_LABELS = {
    fl.FLAG_INFO: 'INFO ',
    fl.FLAG_ENTER: 'ENTER',
    fl.FLAG_EXIT: 'EXIT ',
    fl.FLAG_ERR: 'ERR  ',
}

FLUSH_RC_NAMES = {
    0: 'OK',
    1: 'OPEN_FAIL',
    2: 'WRITE_FAIL',
    3: 'CLOSE_FAIL',
}

VIEW_KIND_NAMES = {
    0: 'PhotoLV',
    1: 'MovieLV',
    2: 'Playback',
    3: 'iMenu',
    4: 'Menu',
}


def decode_mask(mask):
    names = []
    for bit in range(32):
        if mask & (1 << bit):
            names.append(fl.BIT_NAMES.get(bit, f'BIT{bit}'))
    return names


def parse_file(path):
    raw = Path(path).read_bytes()
    if len(raw) < fl.HEADER_BYTES:
        raise ValueError(f'{path}: too short ({len(raw)} bytes)')
    hdr_words = struct.unpack_from('<16I', raw, 0)
    magic, version, capacity, stride = hdr_words[0:4]
    if magic != fl.MAGIC or version != fl.VERSION or stride != fl.STRIDE:
        raise ValueError(f'{path}: invalid header magic={magic:#x} ver={version} stride={stride}')
    expected_len = fl.HEADER_BYTES + capacity * stride
    if len(raw) < expected_len:
        raise ValueError(f'{path}: truncated ({len(raw)} < {expected_len})')

    header = dict(
        path=str(path),
        magic='WFL1',
        version=version,
        capacity=capacity,
        stride=stride,
        write_seq=hdr_words[4],
        flushed_seq=hdr_words[5],
        flush_count=hdr_words[6],
        flush_errors=hdr_words[7],
        last_flush_ms=hdr_words[8],
        last_hb_ms=hdr_words[9],
        boot_ms=hdr_words[10],
        active_mask=hdr_words[11],
        active_hooks=decode_mask(hdr_words[11]),
        tick_count=hdr_words[12],
        dropped=hdr_words[13],
        last_flush_rc=hdr_words[14],
        last_flush_rc_name=FLUSH_RC_NAMES.get(hdr_words[14], f'RC_{hdr_words[14]}'),
        flush_busy=hdr_words[15],
    )

    records = []
    for slot in range(capacity):
        off = fl.HEADER_BYTES + slot * stride
        seq, ms, event, flags, state, lr, arg0, arg1, arg2, active = struct.unpack_from('<IIHBBIIIII', raw, off)
        if seq == 0:
            continue
        ui_phase = state & 0xF
        view_kind = (state >> 4) & 0xF
        records.append(dict(
            seq=seq,
            ms=ms,
            event=event,
            event_name=fl.EVENT_NAMES.get(event, f'EVT_{event:#06x}'),
            flags=flags,
            flag_name=FLAG_LABELS.get(flags, f'F{flags}'),
            ui_phase=ui_phase,
            view_kind=view_kind,
            view_name=VIEW_KIND_NAMES.get(view_kind, f'V{view_kind}'),
            lr=lr,
            arg0=arg0,
            arg1=arg1,
            arg2=arg2,
            active_mask=active,
            active_hooks=decode_mask(active),
        ))
    records.sort(key=lambda r: r['seq'])

    # Find unmatched ENTER events (entered but never exited later in the visible ring)
    open_enters = {}
    for rec in records:
        if rec['flags'] == fl.FLAG_ENTER:
            open_enters[rec['event']] = rec
        elif rec['flags'] == fl.FLAG_EXIT:
            open_enters.pop(rec['event'], None)

    return dict(header=header, records=records, unmatched_enters=list(open_enters.values()))


def pick_latest(target):
    p = Path(target)
    if p.is_file():
        return [parse_file(p)]
    candidates = []
    for name in ('WL-DBG0.BIN', 'WL-DBG1.BIN'):
        for sub in (p / name, p / 'Z30' / name):
            if sub.is_file():
                try:
                    candidates.append(parse_file(sub))
                except ValueError as exc:
                    print(f'[WARN] skipping {sub}: {exc}', file=sys.stderr)
    if not candidates:
        raise FileNotFoundError(f'No valid WL-DBG0.BIN / WL-DBG1.BIN found under {p}')
    candidates.sort(key=lambda d: (d['header']['write_seq'], d['header']['flush_count']), reverse=True)
    return candidates


def format_args(rec):
    e = rec['event']
    a0, a1, a2 = rec['arg0'], rec['arg1'], rec['arg2']
    if e == fl.EVT_BOOT_INIT:
        return f'tail={a0:#010x} size={a1} features={a2}'
    if e == fl.EVT_HEARTBEAT:
        slot = (a2 >> 16) & 0xFF
        busy = (a2 >> 8) & 0xFF
        code = a2 & 0xFF
        return f'ticks={a0} movfs_open={a1} plut(slot={slot},busy={busy},code={code})'
    if e == fl.EVT_LUT_HOOK:
        if rec['flags'] == fl.FLAG_ENTER:
            return f'site={a0:#x} slot={a1} kind={a2}'
        return f'site={a0:#x} code={a1} ms={a2}'
    if e == fl.EVT_LUT_LOAD:
        if rec['flags'] == fl.FLAG_ENTER:
            return f'slot={a0} table={a1:#x} pool={a2}'
        return f'slot={a0} rc={a1} load_ms={a2}'
    if e == fl.EVT_LUT_REL:
        return f'wrapper={a0:#x} pool={a1} loaded_slot={a2}'
    if e == fl.EVT_LUT_TEARDOWN:
        return f'pool={a0} state={a1:#x}'
    if e == fl.EVT_CAP_GATE:
        return f'site={a0:#x} ctx={a1:#x} args={a2:#x}'
    if e == fl.EVT_MENU_ACTION:
        return f'page={a0} row={a1} obj_or_res={a2:#x}'
    if e in (fl.EVT_CFG_READ, fl.EVT_CFG_WRITE):
        tag = struct.pack('<I', a0).decode('ascii', 'replace')
        return f'tag={tag!r}({a0:#x}) rc={a1}'
    if e == fl.EVT_IMENU_FLIP:
        where = {0: 'iMenu-UP', 1: 'iMenu-DN', 2: 'f1-UP', 3: 'f1-DN'}.get(a0, str(a0))
        return f'where={where} page={a1} cell={a2}'
    if e == fl.EVT_IMENU_STEP:
        return f'code={a0:#x} step_or_taken={a1} ok_or_step={a2}'
    if e == fl.EVT_ASPECT_SEL:
        return f'profile={a0} rc={a1}'
    return f'a0={a0:#x} a1={a1:#x} a2={a2:#x}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target', type=Path, help='SD card drive/Z30 folder or WL-DBG*.BIN file')
    ap.add_argument('--last', type=int, default=80, help='Show last N records (0 = all)')
    ap.add_argument('--json', action='store_true', help='Output JSON')
    args = ap.parse_args()

    parsed_list = pick_latest(args.target)
    best = parsed_list[0]
    if args.json:
        print(json.dumps(best, ensure_ascii=False, indent=2))
        return

    h = best['header']
    print(f"=== Flight Log: {h['path']} ===")
    print(f"write_seq={h['write_seq']} flushed_seq={h['flushed_seq']} "
          f"flushes={h['flush_count']} errors={h['flush_errors']} ({h['last_flush_rc_name']}) "
          f"ticks={h['tick_count']} dropped={h['dropped']}")
    print(f"boot_ms={h['boot_ms']} last_hb_ms={h['last_hb_ms']} last_flush_ms={h['last_flush_ms']}")

    if h['active_mask']:
        print(f"\n[!!! STUCK HOOKS DETECTED !!!] active_mask={h['active_mask']:#010x} -> {', '.join(h['active_hooks'])}")
    else:
        print("active_mask=0x00000000 (no hook currently stuck at flush time)")

    if best['unmatched_enters']:
        print("\n[!] Unmatched ENTER without EXIT in ring:")
        for u in best['unmatched_enters']:
            print(f"    seq={u['seq']} ms={u['ms']} {u['event_name']} {format_args(u)} lr={u['lr']:#x}")

    recs = best['records']
    if args.last > 0 and len(recs) > args.last:
        print(f"\n--- Showing last {args.last} of {len(recs)} records ---")
        recs = recs[-args.last:]
    else:
        print(f"\n--- Showing all {len(recs)} records ---")

    prev_ms = None
    for r in recs:
        dt = f'+{r["ms"] - prev_ms:5d}ms' if prev_ms is not None else '   start'
        prev_ms = r['ms']
        act = f" ACT=[{','.join(r['active_hooks'])}]" if r['active_hooks'] else ''
        print(f"#{r['seq']:5d} {r['ms']:8d}ms ({dt}) {r['flag_name']} {r['event_name']:13s} "
              f"[{r['view_name']:8s} P{r['ui_phase']}] {format_args(r)}{act}")


if __name__ == '__main__':
    main()
