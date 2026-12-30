# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Commands for when the console can't be used: python -m speech_to_speech.management --help"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from speech_to_speech.certificates import DEFAULT_PROVISIONER, new_ca_key
from speech_to_speech.management.setup import database_path
from speech_to_speech.management.store import KEY, NotFound, Store, StoreError, is_set_up


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m speech_to_speech.management")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("keys", help="list the device keys")
    commands.add_parser("revoke", help="remove a device key; the device is disconnected at once").add_argument("id")
    reset = commands.add_parser("reset-certificate", help="let a device in with its key alone once more")
    reset.add_argument("id")
    ca = commands.add_parser("new-ca-key", help="make the key for getting certificates from step-ca")
    ca.add_argument("file")
    commands.add_parser("reset-api-keys", help="after S2S_SECRETS_KEY was lost: forget the services' API keys")
    args = parser.parse_args(argv)
    if args.command == "new-ca-key":
        private, provisioner = new_ca_key(os.environ.get("CA_PROVISIONER", "").strip() or DEFAULT_PROVISIONER)
        try:
            with open(os.open(args.file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                json.dump(private, file)
        except OSError as exc:
            sys.exit(f"{args.file}: {exc.strerror}")
        print(f"Saved in {Path(args.file).resolve()}. Keep it secret. Add this to the CA's provisioners:")
        print(json.dumps(provisioner, indent=2))
        return
    path, secrets_key = database_path(os.environ), os.environ.get("S2S_SECRETS_KEY", "").strip()
    try:
        if not is_set_up(path):
            sys.exit(f"There is no database at {path}.")
        if args.command == "reset-api-keys":
            names = Store.reset_api_keys(path, secrets_key)
            print(f"These need their API key again: {', '.join(names) or 'none'}. Then restart s2s.")
            return
        store = Store(path, secrets_key)
        if args.command == "keys":
            for key in store.listing(KEY):
                print(f"{key['id']}  {key['name']}  (last used: {key['last_used'] or 'never'})")
        elif args.command == "reset-certificate":
            print(
                f"Done: {store.reset_certificate(args.id)} can use its key alone, and is tied to its next certificate."
            )
        else:
            print(f"Revoked: {store.remove(KEY, args.id)}")
    except NotFound:
        sys.exit("There is no key with that ID. 'keys' lists them.")
    except StoreError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
