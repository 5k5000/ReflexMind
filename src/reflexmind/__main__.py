"""Run a Primary Generator and submit a single text event."""

import argparse
import sys

from . import ReflexMind
from .session import INJECTION_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Local checkpoint directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--event", required=True)
    parser.add_argument("--event-at-token", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=768)
    parser.add_argument("--max-event-tokens", type=int, default=256)
    parser.add_argument(
        "--injection-mode", choices=INJECTION_MODES, default="incremental"
    )
    args = parser.parse_args()
    if not 1 <= args.event_at_token < args.max_steps or args.max_event_tokens < 1:
        parser.error(
            "Use a positive event token and event budget, with max-steps greater than event-at-token"
        )

    event_id = None
    with ReflexMind(args.model_path) as model, model.session(
        max_event_tokens=args.max_event_tokens, injection_mode=args.injection_mode
    ) as session:
        session.start([{"role": "user", "content": args.prompt}])
        for _ in range(args.max_steps - 1):
            if event_id is None and (
                len(session.writer_token_ids) >= args.event_at_token
                or not session.has_work
            ):
                event_id = session.submit_event(args.event)
            if not session.has_work:
                break
            step = session.step()
            for index, action in step.decisions:
                print(f"event {index}: {action}", file=sys.stderr)
        print(session.writer_text)


if __name__ == "__main__":
    main()
