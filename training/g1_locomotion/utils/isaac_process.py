"""Keep Isaac Sim shutdown from taking ownership of the CLI exit status."""

import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

_COMPLETION_ENV = "_G1_ISAAC_COMPLETION_FILE"


def run_supervised(main):
    marker = os.environ.pop(_COMPLETION_ENV, None)
    if marker is not None:
        main()
        Path(marker).touch(exist_ok=False)
        return 0

    # 每次启动使用独占完成标记，旧日志或 Kit 的退出码 0 不能算作成功。
    with tempfile.TemporaryDirectory(prefix="g1-isaac-") as directory:
        completion = Path(directory) / "complete"
        child_env = {**os.environ, _COMPLETION_ENV: str(completion)}
        result = subprocess.run([sys.executable, "-u", *sys.argv], env=child_env, check=False)
        if result.returncode < 0:
            return 128 - result.returncode
        if result.returncode:
            return result.returncode
        if not completion.is_file():
            print("Isaac Sim worker exited with status 0 before completion.", file=sys.stderr, flush=True)
            return 1
        return 0


def parse_args(parser):
    try:
        return parser.parse_args()
    except SystemExit as exc:
        if exc.code != 0:
            raise
        return None  # argparse --help 正常结束，无需启动 Kit。


@contextmanager
def isaac_session(args):
    from isaaclab.app import AppLauncher

    callbacks = []
    failed = False
    try:
        app = AppLauncher(args, fast_shutdown=False).app
        callbacks.append(app.close)
        yield callbacks.append
    except BaseException:
        failed = True
        # 清理或 Kit 原生退出前写出完整错误栈。
        traceback.print_exc()
        raise
    finally:
        cleanup_error = None
        for close in reversed(callbacks):
            try:
                close()
            except BaseException as exc:
                print("Error while closing the Isaac Sim session:", file=sys.stderr, flush=True)
                traceback.print_exc()
                if cleanup_error is None:
                    cleanup_error = exc
        if not failed and cleanup_error is not None:
            raise cleanup_error
