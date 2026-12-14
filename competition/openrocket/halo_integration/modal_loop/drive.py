"""Drive the deployed live loop (live_loop.py) from this machine.

    python drive.py check                                      CPU only: the recipe parses and the environment builds
    python drive.py smoke [--server-run ID] [--keep-server]    wait for 3 steps of 8 rollouts and print the result
    python drive.py run [--server-run ID] [--resume-run RUN]   start the full recipe and return; it runs without us
    python drive.py eval RUN/STEP [--samples N] [--server-run ID]  score a checkpoint and the base model on every brief
    python drive.py result CALL_ID                             a started run's result, once it has one
    python drive.py stop SERVER_RUN                            stop a server left up

Every command takes `--set key=json` to override a recipe key, for example `--set max_steps=120`.
"""

import argparse
import json

import modal  # ty: ignore[import-not-found]

APP = "halo-mini-live-loop"
SMOKE = {
    "max_steps": 3,
    "num_generations": 8,
    "gradient_accumulation_steps": 8,
    "max_concurrent_rollouts": 8,
    "save_strategy": "no",
}


def _function(name: str) -> modal.Function:
    """Look up one function of the deployed app.

    Args:
        name: The function's name in live_loop.py.

    Returns:
        A handle to the deployed function.
    """
    return modal.Function.from_name(APP, name)


def main() -> None:
    """Run the command given on the command line against the deployed app."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "run", "eval", "result", "stop", "check"])
    parser.add_argument("target", nargs="?")
    parser.add_argument("--server-run")
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument("--resume-run", help="continue this run from its last checkpoint")
    parser.add_argument("--samples", type=int, default=1, help="eval episodes per brief")
    parser.add_argument("--check", action="store_true", help="eval: no server, parse and build only")
    parser.add_argument("--set", action="append", default=[], help="recipe override as key=json")
    args = parser.parse_args()
    overrides = {key: json.loads(value) for key, value in (item.split("=", 1) for item in args.set)}
    if args.command == "check":
        print("dataset:", _function("prepare_dataset").remote())
        print(json.dumps(_function("preflight").remote({**SMOKE, **overrides}), indent=1))
    elif args.command == "smoke":
        _function("prepare_dataset").remote()
        result = _function("launch").remote({**SMOKE, **overrides}, args.server_run, args.keep_server)
        print(json.dumps(result, indent=1)[:14000])
    elif args.command == "run":
        _function("prepare_dataset").remote()
        if args.resume_run:
            overrides = {**overrides, "resume_from_checkpoint": True}
        call = _function("launch").spawn(overrides, args.server_run, args.keep_server, args.resume_run)
        print("started:", call.object_id)
    elif args.command == "eval":
        run, _, step = (args.target or "").partition("/")
        if not run or not step.isdigit():
            raise SystemExit("eval needs RUN/STEP, for example 1207-101838-10995d/60")
        if args.check:
            print(json.dumps(_function("evaluate").remote(run, int(step), check=True), indent=1)[:14000])
            return
        call = _function("evaluate").spawn(
            run, int(step), samples=args.samples, server_run=args.server_run, keep_server=args.keep_server
        )
        print("started:", call.object_id)
    elif args.command == "result":
        print(json.dumps(modal.FunctionCall.from_id(args.target).get(timeout=5), indent=1)[:14000])
    else:
        print("stopping:", _function("stop_server").remote(args.target))


if __name__ == "__main__":
    main()
