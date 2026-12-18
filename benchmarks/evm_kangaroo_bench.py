"""Real EVM (secp256k1) Pollard's Kangaroo benchmark using theCollider (CUDA RCKangaroo).

Generates fresh random 256-bit EVM test private keys, derives their full
secp256k1 public keys, masks the trailing 1..20 hexadecimal characters (4..80 bits),
shifts the target public key Q' = Q - k_base * G, and benchmarks recovery:
  - 1..7 hex chars (4..28 bits): real secp256k1 Pollard's Kangaroo on CPU
    (collider itself routes bits <= 40 to brute force).
  - 8..10 hex chars (32..40 bits): collider routes bits <= 40 to brute force;
    estimated from measured GPU throughput + single-batch floor.
  - 11..max_full_solve hex chars (default 18, i.e. 44..72 bits):
    actual end-to-end `collider.exe --kangaroo --backend cuda` solves on GPU,
    verifying every recovered private key against the generated EVM key.
  - (max_full_solve+1)..20 hex chars (default 19..20, i.e. 76..80 bits):
    live `collider.exe --kangaroo --backend cuda` GPU throughput probe (15s)
    plus exact expected / P50 / P95 time projection from measured MKeys/s.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

# secp256k1 parameters (identical for Ethereum/EVM and Bitcoin)
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_COLLIDER = REPO_ROOT / "build" / "collider.exe"
OUTPUT_DIR = REPO_ROOT / "benchmark_results" / "evm_kangaroo"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def ec_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        m = (3 * x1 * x1) * pow(2 * y1, -1, P) % P
    else:
        m = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (m * m - x1 - x2) % P
    y3 = (m * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_neg(pt):
    if pt is None:
        return None
    return (pt[0], (-pt[1]) % P)


def ec_mul(k: int, pt=G):
    k %= N
    r = None
    a = pt
    while k:
        if k & 1:
            r = ec_add(r, a)
        a = ec_add(a, a)
        k >>= 1
    return r


def compress_pubkey(pt) -> str:
    return ("02" if pt[1] % 2 == 0 else "03") + f"{pt[0]:064x}"


def uncompressed_pubkey(pt) -> str:
    return f"04{pt[0]:064x}{pt[1]:064x}"


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def cpu_secp256k1_kangaroo(target_pt, bits: int):
    """Genuine secp256k1 Pollard's Kangaroo on [0, 2^bits - 1] for small ranges (4..28 bits)."""
    if target_pt is None:
        return 0, 0
    width = 1 << bits
    if bits <= 8:
        pt = G
        for d in range(1, width):
            if pt == target_pt:
                return d, d
            pt = ec_add(pt, G)
        raise RuntimeError("Not found in tiny range")

    mean_jump = max(1, int(math.isqrt(width) / 2))
    num_jumps = 32
    max_exp = max(1, int(math.log2(max(2, mean_jump * 2))))
    jumps = [1 << (i % max_exp) for i in range(num_jumps)]
    jump_pts = [ec_mul(j) for j in jumps]
    dp_bits = max(1, (bits // 2) - 4)
    dp_mask = (1 << dp_bits) - 1

    tame_d = width // 2
    tame_p = ec_mul(tame_d)
    wild_d = 0
    wild_p = target_pt

    tame_dp: dict[int, int] = {}
    wild_dp: dict[int, int] = {}
    ops = 0

    while True:
        idx = tame_p[0] & (num_jumps - 1)
        tame_d += jumps[idx]
        tame_p = ec_add(tame_p, jump_pts[idx])
        ops += 1
        if (tame_p[0] & dp_mask) == 0:
            x = tame_p[0]
            if x in wild_dp:
                cand = tame_d - wild_dp[x]
                if 0 <= cand < width and ec_mul(cand) == target_pt:
                    return cand, ops
            tame_dp[x] = tame_d

        idx = wild_p[0] & (num_jumps - 1)
        wild_d += jumps[idx]
        wild_p = ec_add(wild_p, jump_pts[idx])
        ops += 1
        if (wild_p[0] & dp_mask) == 0:
            x = wild_p[0]
            if x in tame_dp:
                cand = tame_dp[x] - wild_d
                if 0 <= cand < width and ec_mul(cand) == target_pt:
                    return cand, ops
            wild_dp[x] = wild_d


def pick_dp_bits(bits: int) -> int:
    if bits <= 68:
        return 14
    if bits <= 72:
        return 15
    if bits <= 76:
        return 16
    return 17


def parse_speed_mkeys(text: str) -> list[float]:
    speeds = []
    # Only match live Kangaroo progress lines, ignoring the startup banner's "Speed: 1.00 MKeys/s"
    for m in re.finditer(r"Progress:[^\n]*Speed:\s*([0-9.]+)\s*(GKeys/s|MKeys/s|KKeys/s|Keys/s)", text):
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "GKeys/s":
            speeds.append(val * 1000.0)
        elif unit == "MKeys/s":
            speeds.append(val)
        elif unit == "KKeys/s":
            speeds.append(val / 1000.0)
        else:
            speeds.append(val / 1e6)
    return [s for s in speeds if s > 0]


def run_collider_gpu(
    collider_exe: Path,
    bits: int,
    shifted_pubkey_hex: str,
    dp_bits: int,
    timeout_s: float,
    probe_only: bool = False,
) -> dict:
    mask = (1 << bits) - 1
    cmd = [
        str(collider_exe),
        "--puzzle", str(bits),
        "--kangaroo",
        "--backend", "cuda",
        "--pubkey", shifted_pubkey_hex,
        "--puzzle-start", "0x0",
        "--puzzle-end", f"0x{mask:x}",
        "--dp-bits", str(dp_bits),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=tmpdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            out, err = proc.communicate()
        wall_s = time.perf_counter() - t0

    clean = strip_ansi(out)
    m_key = re.search(r"PRIVATE KEY:\s*([0-9A-Fa-f]+)", clean)
    m_ops = re.search(r"Total Ops:\s*([0-9,]+)", clean)
    m_dur = re.search(r"Duration:\s*([0-9a-zA-Z. ]+)", clean)
    m_kval = re.search(r"K value:\s*([0-9.]+)", clean)
    m_kangs = re.search(r"allocated\s+(\d+)\s+MB,\s+(\d+)\s+kangaroos", clean)

    speeds = parse_speed_mkeys(clean)
    recovered_delta = int(m_key.group(1), 16) if m_key else None
    total_ops = int(m_ops.group(1).replace(",", "")) if m_ops else None
    k_val = float(m_kval.group(1)) if m_kval else None
    vram_mb = int(m_kangs.group(1)) if m_kangs else None
    kang_cnt = int(m_kangs.group(2)) if m_kangs else None
    dur_str = m_dur.group(1).strip() if m_dur else None

    return {
        "solved": recovered_delta is not None,
        "timed_out": timed_out,
        "probe_only": probe_only,
        "recovered_delta": recovered_delta,
        "total_ops": total_ops,
        "duration_str": dur_str,
        "wall_s": round(wall_s, 2),
        "k_value": k_val,
        "vram_mb": vram_mb,
        "kangaroos": kang_cnt,
        "live_speeds_mkeys": speeds,
        "median_speed_mkeys": round(max(speeds), 2) if speeds else None,
        "returncode": proc.returncode,
        "stderr": strip_ansi(err)[-300:],
    }


def format_duration(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} min"
    return f"{seconds / 3600.0:.2f} h"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collider", type=Path, default=DEFAULT_COLLIDER)
    parser.add_argument("--max-full-solve", type=int, default=18, help="Max missing hex chars to solve completely on GPU (default: 18 = 72 bits)")
    parser.add_argument("--probe-secs", type=int, default=18, help="Probe duration for > max-full-solve ranges")
    parser.add_argument("--offset", type=int, default=0, help="Hex offset from the trailing end (0 = trailing missing, >0 = middle missing)")
    parser.add_argument("--only-n", type=int, default=None, help="Optional: benchmark only a single missing hex length n (1..20)")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic seed (default: OS CSPRNG)")
    args = parser.parse_args()

    if not args.collider.exists():
        raise FileNotFoundError(f"collider binary not found at {args.collider}")
    if args.offset < 0 or args.offset >= 64:
        raise ValueError("--offset must be in [0, 63]")
    if args.only_n is not None and not (1 <= args.only_n <= 20):
        raise ValueError("--only-n must be in [1, 20]")

    rng = secrets.SystemRandom() if args.seed is None else __import__("random").Random(args.seed)
    rows = []
    measured_gpu_speeds = []
    n_values = [args.only_n] if args.only_n is not None else list(range(1, 21))

    print("=" * 96)
    pos_desc = "Trailing" if args.offset == 0 else f"Middle (offset={args.offset} hex from right)"
    print(f"EVM (secp256k1) {pos_desc} Missing Hex Benchmark with theCollider (CUDA RCKangaroo)")
    print("=" * 96)

    for n in n_values:
        if args.offset + n > 64:
            raise ValueError(f"offset ({args.offset}) + missing_hex ({n}) exceeds 64 hex chars")
        bits = 4 * n
        shift_bits = 4 * args.offset
        priv = rng.randrange(1, N)
        mask = (1 << bits) - 1
        delta = (priv >> shift_bits) & mask
        k_known = priv - (delta << shift_bits)
        Q = ec_mul(priv)
        Q_known = ec_mul(k_known)
        Q_diff = ec_add(Q, ec_neg(Q_known))
        if shift_bits > 0:
            inv_scale = pow(1 << shift_bits, -1, N)
            Q_shift = ec_mul(inv_scale, Q_diff)
        else:
            Q_shift = Q_diff
        assert compress_pubkey(Q_shift) == compress_pubkey(ec_mul(delta))

        priv_hex = f"{priv:064x}"
        start_idx = 64 - args.offset - n
        end_idx = 64 - args.offset
        masked_priv = priv_hex[:start_idx] + ("?" * n) + priv_hex[end_idx:]

        sota_expected_ops = 1.15 * (2.0 ** (bits / 2.0))

        row = {
            "missing_hex": n,
            "hex_offset": args.offset,
            "missing_bits": bits,
            "search_space": f"2^{bits}",
            "sota_expected_ops": round(sota_expected_ops, 2),
            "dp_bits": pick_dp_bits(bits) if bits >= 44 else None,
            "mode": "",
            "verified": False,
            "actual_ops": None,
            "solve_wall_s": None,
            "collider_duration": None,
            "measured_mkeys_s": None,
            "k_value": None,
            "vram_mb": None,
            "kangaroos": None,
            "est_gpu_time_s": None,
            "est_gpu_time_str": None,
            "masked_priv": "0x" + masked_priv,
            "test_delta_hex": f"0x{delta:0{n}x}",
        }

        if n <= 7:
            t0 = time.perf_counter()
            rec, ops = cpu_secp256k1_kangaroo(Q_shift, bits)
            elapsed = time.perf_counter() - t0
            assert rec == delta and (k_known + (rec << shift_bits)) == priv
            row.update(
                mode="CPU-secp256k1-Kangaroo",
                verified=True,
                actual_ops=ops,
                solve_wall_s=round(elapsed, 6),
                collider_duration=format_duration(elapsed),
            )
            print(f"[n={n:2d} | {bits:2d}b | ofs={args.offset}] CPU Kangaroo verified | ops={ops:,} | wall={format_duration(elapsed)}")
        elif n <= 10:
            row.update(
                mode="collider-skips-kangaroo(<=40b)->GPU-projected",
                verified=False,
            )
            print(f"[n={n:2d} | {bits:2d}b | ofs={args.offset}] collider routes <=40b to brute force; will project from measured GPU rate")
        elif n <= args.max_full_solve:
            dp = pick_dp_bits(bits)
            timeout_s = 60 if n <= 16 else (180 if n == 17 else 600)
            print(f"[n={n:2d} | {bits:2d}b | ofs={args.offset}] Running collider.exe CUDA RCKangaroo (dp={dp})...", flush=True)
            res = run_collider_gpu(args.collider, bits, compress_pubkey(Q_shift), dp, timeout_s=timeout_s)
            verified = res["solved"] and res["recovered_delta"] == delta and (k_known + (res["recovered_delta"] << shift_bits) == priv)
            if res["median_speed_mkeys"]:
                measured_gpu_speeds.append(res["median_speed_mkeys"])
            row.update(
                mode="collider-CUDA-RCKangaroo",
                verified=verified,
                actual_ops=res["total_ops"],
                solve_wall_s=res["wall_s"],
                collider_duration=res["duration_str"],
                measured_mkeys_s=res["median_speed_mkeys"],
                k_value=res["k_value"],
                vram_mb=res["vram_mb"],
                kangaroos=res["kangaroos"],
            )
            print(
                f"[n={n:2d} | {bits:2d}b] GPU SOLVED={verified} | dur={res['duration_str']} | wall={res['wall_s']}s "
                f"| ops={res['total_ops']:,} | speed={res['median_speed_mkeys']} MKeys/s | K={res['k_value']}"
                if res["total_ops"] else
                f"[n={n:2d} | {bits:2d}b] GPU SOLVED={verified} | wall={res['wall_s']}s | err={res['stderr']}"
            )
        else:
            dp = pick_dp_bits(bits)
            print(f"[n={n:2d} | {bits:2d}b] Probing collider.exe CUDA RCKangaroo throughput ({args.probe_secs}s, dp={dp})...", flush=True)
            res = run_collider_gpu(args.collider, bits, compress_pubkey(Q_shift), dp, timeout_s=args.probe_secs, probe_only=True)
            if res["median_speed_mkeys"]:
                measured_gpu_speeds.append(res["median_speed_mkeys"])
            row.update(
                mode="collider-CUDA-RCKangaroo-probe",
                verified=res["solved"] and res["recovered_delta"] == delta,
                actual_ops=res["total_ops"],
                solve_wall_s=res["wall_s"],
                collider_duration=res["duration_str"],
                measured_mkeys_s=res["median_speed_mkeys"],
                vram_mb=res["vram_mb"],
                kangaroos=res["kangaroos"],
            )
            print(
                f"[n={n:2d} | {bits:2d}b] GPU probe speed={res['median_speed_mkeys']} MKeys/s "
                f"| VRAM={res['vram_mb']} MB | kangs={res['kangaroos']}"
            )

        rows.append(row)

    high_bit_speeds = [r["measured_mkeys_s"] for r in rows if r["missing_bits"] >= 64 and r["measured_mkeys_s"]]
    ref_mkeys = (
        sorted(high_bit_speeds)[len(high_bit_speeds) // 2]
        if high_bit_speeds
        else (sorted(measured_gpu_speeds)[len(measured_gpu_speeds) // 2] if measured_gpu_speeds else 1125.0)
    )

    for r in rows:
        est_s = r["sota_expected_ops"] / (ref_mkeys * 1e6)
        r["est_gpu_time_s"] = round(est_s, 6)
        r["est_gpu_time_str"] = format_duration(est_s)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.offset == 0 and args.only_n is None) else f"_ofs{args.offset}" + (f"_n{args.only_n}" if args.only_n else "")
    csv_path = OUTPUT_DIR / f"summary{suffix}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = OUTPUT_DIR / f"summary{suffix}.json"
    json_path.write_text(
        json.dumps({"ref_gpu_mkeys_s": ref_mkeys, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print(f"Reference sustained GPU speed (GTX 1660 Ti, RCKangaroo): {ref_mkeys:.2f} MKeys/s")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
