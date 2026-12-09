#!/usr/bin/env python3
"""Unified CLI for the colab-llm skill.

Wraps google-colab-cli and colab-llm's scripts/deploy_colab.py
with macOS SSL_CERT_FILE auto-injection and convenient status/deploy/resize/sync/stop subcommands.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _discover_repo(explicit: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    env_repo = os.environ.get("COLAB_LLM_REPO")
    if env_repo:
        candidates.append(Path(env_repo).expanduser())
    here = Path(__file__).resolve()
    # When invoked directly from <repo>/skills/colab-llm/scripts/colab_llm.py
    if len(here.parents) >= 4:
        candidates.append(here.parents[3])
    candidates.extend([
        Path.cwd(),
        Path.home() / "colab-llm",
        Path.home() / "project" / "colab-llm",
        Path.home() / "projects" / "colab-llm",
        Path.home() / "workspace" / "colab-llm",
    ])
    for c in candidates:
        if (c / "scripts" / "deploy_colab.py").is_file():
            return c
    sys.exit(
        "找不到 colab-llm 仓库（缺少 scripts/deploy_colab.py）。\n"
        "请先克隆：git clone https://github.com/madneal/colab-llm ~/colab-llm\n"
        "或通过 --repo /path/to/colab-llm 或环境变量 COLAB_LLM_REPO 指定路径。"
    )


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    if not env.get("SSL_CERT_FILE"):
        candidates = []
        try:
            import certifi  # type: ignore
            candidates.append(Path(certifi.where()))
        except Exception:
            pass
        candidates.extend(
            Path.home().glob(".local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem")
        )
        candidates.append(Path("/etc/ssl/cert.pem"))
        for c in candidates:
            if c.is_file():
                env["SSL_CERT_FILE"] = str(c)
                break
    return env


def _run(cmd: list[str], check: bool = True) -> int:
    res = subprocess.run(cmd, env=_colab_env())
    if check and res.returncode != 0:
        sys.exit(res.returncode)
    return res.returncode


def cmd_status(_args: argparse.Namespace) -> None:
    print("=== Colab Compute Units & Eligible GPUs ===")
    _run(["colab", "usage"], check=False)
    print("\n=== Active Sessions ===")
    _run(["colab", "sessions"], check=False)


def cmd_deploy(args: argparse.Namespace) -> None:
    repo = _discover_repo(args.repo)
    cmd = [sys.executable, str(repo / "scripts" / "deploy_colab.py"), "--model", args.model]
    if args.session:
        cmd += ["--session", args.session]
    if args.gpu:
        cmd += ["--gpu", args.gpu]
    if args.reuse:
        cmd.append("--reuse")
    if args.from_step != 1:
        cmd += ["--from-step", str(args.from_step)]
    if args.test:
        cmd.append("--test")
    if args.sync_magpie is not None:
        cmd += ["--sync-magpie", args.sync_magpie] if args.sync_magpie else ["--sync-magpie"]
    if args.sync_paseo:
        cmd.append("--sync-paseo")
    if args.paseo_label:
        cmd += ["--paseo-label", args.paseo_label]
    if args.keepalive:
        cmd.append("--keepalive")
    _run(cmd)


def cmd_resize(args: argparse.Namespace) -> None:
    repo = _discover_repo(args.repo)
    cmd = [
        sys.executable,
        str(repo / "scripts" / "deploy_colab.py"),
        "--session", args.session,
        "--resize-ctx", str(args.ctx),
        "--kv-type", args.kv,
        "--parallel", str(args.parallel),
    ]
    if args.magpie:
        cmd += ["--sync-magpie", args.magpie]
    _run(cmd)


def cmd_keepalive(args: argparse.Namespace) -> None:
    repo = _discover_repo(args.repo)
    cmd = [
        sys.executable,
        str(repo / "scripts" / "deploy_colab.py"),
        "--session", args.session,
        "--keepalive-only",
    ]
    _run(cmd)


def cmd_sync(args: argparse.Namespace) -> None:
    repo = _discover_repo(args.repo)
    env_path = repo / ".env"
    if not env_path.is_file():
        sys.exit(f"找不到 {env_path}，请先部署或手动提供配置。")
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            values[k.strip()] = v.strip()
    sys.path.insert(0, str(repo / "scripts"))
    import deploy_colab  # type: ignore

    ctx = args.ctx or values.get("COLAB_LLM_CTX", "192k")
    deploy_colab.sync_magpie(args.provider, values, default_ctx=ctx)
    if args.paseo:
        model = values.get("COLAB_LLM_MODEL", "qwen4-35b-cyber")
        deploy_colab.sync_paseo(args.provider, model, label=args.paseo_label)


def cmd_stop(args: argparse.Namespace) -> None:
    _run(["colab", "stop", "-s", args.session])
    print("\n=== Updated Balance ===")
    _run(["colab", "usage"], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab LLM skill CLI")
    ap.add_argument("--repo", type=Path, default=None, help="colab-llm 仓库路径（默认自动探测或读取 COLAB_LLM_REPO）")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="查看 Colab 余额、可用 GPU 与运行中的会话")

    p_dep = sub.add_parser("deploy", help="部署加固版 Colab LLM 服务")
    p_dep.add_argument("--model", choices=("glm", "flash-next", "qwen4-35b", "qwen4-cyber", "qwen27b"), default="qwen4-cyber")
    p_dep.add_argument("--session", "-s", default=None)
    p_dep.add_argument("--gpu", default=None, help="L4 / A100 / G4 / H100")
    p_dep.add_argument("--reuse", action="store_true")
    p_dep.add_argument("--from-step", type=int, default=1)
    p_dep.add_argument("--test", action="store_true")
    p_dep.add_argument("--sync-magpie", nargs="?", const="", default=None)
    p_dep.add_argument("--sync-paseo", action="store_true")
    p_dep.add_argument("--paseo-label", default=None)
    p_dep.add_argument("--keepalive", action="store_true")

    p_res = sub.add_parser("resize", help="热调整运行中会话的 llama-server 上下文长度")
    p_res.add_argument("--session", "-s", required=True)
    p_res.add_argument("--ctx", type=int, required=True, help="目标上下文 tokens（如 196608 / 131072）")
    p_res.add_argument("--kv", default="q4_0", choices=("q4_0", "q8_0", "f16"))
    p_res.add_argument("--parallel", type=int, default=1)
    p_res.add_argument("--magpie", default=None, help="同步更新 Magpie provider id（如 colab-qwen4）")

    p_ka = sub.add_parser("keepalive", help="每 5 分钟向已有会话发送心跳保活")
    p_ka.add_argument("--session", "-s", required=True)

    p_sync = sub.add_parser("sync", help="从仓库 .env 重新同步到 Magpie / Paseo")
    p_sync.add_argument("--provider", required=True, help="Magpie provider id（如 colab-qwen4）")
    p_sync.add_argument("--ctx", default=None, help="覆盖上下文大小（如 192k）")
    p_sync.add_argument("--paseo", action="store_true", help="同时写入 ~/.paseo/config.json")
    p_sync.add_argument("--paseo-label", default=None)

    p_stop = sub.add_parser("stop", help="停止指定 Colab 会话并释放 GPU")
    p_stop.add_argument("--session", "-s", required=True)

    args = ap.parse_args()
    {
        "status": cmd_status,
        "deploy": cmd_deploy,
        "resize": cmd_resize,
        "keepalive": cmd_keepalive,
        "sync": cmd_sync,
        "stop": cmd_stop,
    }[args.command](args)


if __name__ == "__main__":
    main()
