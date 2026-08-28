import hashlib
import json
import math
import re
from typing import Any

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()


REQUIRED_FILES = {
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
}

UNSAFE_EXTENSIONS = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
)

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

MANIFEST_FIELDS = [
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
]


# =========================================================
# BASIC HELPERS
# =========================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def to_utf8(value: str) -> bytes:
    return value.encode("utf-8")


def compact_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def utf8_sort(value: str) -> bytes:
    return value.encode("utf-8")


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def safe_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
        and value <= 9007199254740991
    )


# =========================================================
# REQUEST VALIDATION
# =========================================================

def valid_request(body: Any) -> bool:

    if not isinstance(body, dict):
        return False

    policy = body.get("policy")

    if not isinstance(policy, dict):
        return False

    slices = policy.get("requiredSlices")

    if not isinstance(slices, list):
        return False

    if len(slices) == 0:
        return False

    if any(
        not isinstance(x, str) or len(x) == 0
        for x in slices
    ):
        return False

    if len(set(slices)) != len(slices):
        return False

    for field in (
        "license",
        "intendedUse",
        "limitations",
    ):
        if not nonempty_string(policy.get(field)):
            return False

    files = body.get("files")

    if not isinstance(files, dict):
        return False

    for filename, content in files.items():

        if not isinstance(filename, str):
            return False

        if not isinstance(content, str):
            return False

    return True


# =========================================================
# FILE UTF-8 VALIDATION
# =========================================================

def check_utf8(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for name, content in files.items():

        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            violations.add(f"INVALID_FILE:{name}")


# =========================================================
# REQUIRED FILES
# =========================================================

def check_required_files(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for name in REQUIRED_FILES:
        if name not in files:
            violations.add(f"MISSING_FILE:{name}")


# =========================================================
# EXTRA / UNSAFE FILES
# =========================================================

def check_extra_files(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for name in files:

        if name not in REQUIRED_FILES:
            violations.add("UNTRACKED_FILE")

        # Extension check is case-insensitive.
        if name.lower().endswith(UNSAFE_EXTENSIONS):
            violations.add("UNSAFE_WEIGHTS")


# =========================================================
# JSON PARSING
# =========================================================

def parse_json(
    files: dict[str, str],
    filename: str,
    violations: set[str],
) -> Any | None:

    if filename not in files:
        return None

    content = files[filename]

    try:
        raw = content.encode("utf-8")
    except UnicodeEncodeError:
        violations.add(f"INVALID_FILE:{filename}")
        return None

    try:
        return json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        violations.add(f"INVALID_JSON:{filename}")
        return None


# =========================================================
# INVENTORY
# =========================================================

def build_expected_inventory(
    files: dict[str, str],
    violations: set[str],
) -> list[dict[str, Any]]:

    entries = []

    for name, content in files.items():

        # inventory.json does not list itself.
        if name == "inventory.json":
            continue

        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError:
            violations.add(f"INVALID_FILE:{name}")
            continue

        entries.append(
            {
                "name": name,
                "bytes": len(data),
                "sha256": sha256_bytes(data),
            }
        )

    # Required ordering is by UTF-8 filename bytes.
    entries.sort(
        key=lambda item: item["name"].encode("utf-8")
    )

    return entries


def inventory_structure_is_valid(
    inventory: Any,
) -> bool:

    if not isinstance(inventory, list):
        return False

    for entry in inventory:

        if not isinstance(entry, dict):
            return False

        # EXACT key order.
        if list(entry.keys()) != [
            "name",
            "bytes",
            "sha256",
        ]:
            return False

        if not isinstance(entry["name"], str):
            return False

        if (
            not isinstance(entry["bytes"], int)
            or isinstance(entry["bytes"], bool)
            or entry["bytes"] < 0
        ):
            return False

        digest = entry["sha256"]

        if (
            not isinstance(digest, str)
            or HEX64.fullmatch(digest) is None
            or digest != digest.lower()
        ):
            return False

    return True


def inventory_is_compact(
    raw_inventory: str,
    parsed_inventory: Any,
) -> bool:

    try:
        raw = raw_inventory.encode("utf-8")
    except UnicodeEncodeError:
        return False

    try:
        canonical = compact_json(parsed_inventory)
    except (TypeError, ValueError):
        return False

    # The inventory file itself must be the compact representation.
    return raw == canonical


def verify_inventory(
    files: dict[str, str],
    supplied_inventory: Any,
    violations: set[str],
) -> str:

    expected = build_expected_inventory(
        files,
        violations,
    )

    # Validate the actual inventory structure.
    if not inventory_structure_is_valid(
        supplied_inventory
    ):
        violations.add("INVENTORY_MISMATCH")

    else:

        # Check that inventory.json itself is compact.
        raw_inventory = files.get(
            "inventory.json"
        )

        if (
            not isinstance(raw_inventory, str)
            or not inventory_is_compact(
                raw_inventory,
                supplied_inventory,
            )
        ):
            violations.add("INVENTORY_MISMATCH")

        # Exact comparison:
        # names
        # order
        # byte counts
        # hashes
        # duplicates
        # missing entries
        # extra entries
        if supplied_inventory != expected:
            violations.add("INVENTORY_MISMATCH")

    # inventoryDigest is always calculated from OUR
    # recomputed inventory, never from the supplied inventory.
    digest_input = compact_json(expected)

    return sha256_bytes(digest_input)


# =========================================================
# ADAPTER CONFIG
# =========================================================

def verify_adapter_config(
    config: Any,
    violations: set[str],
) -> None:

    if not isinstance(config, dict):
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    if not safe_positive_integer(
        config.get("r")
    ):
        violations.add("INVALID_ADAPTER_CONFIG")

    targets = config.get("target_modules")

    if not isinstance(targets, list):
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    if len(targets) == 0:
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    if any(
        not isinstance(x, str) or len(x) == 0
        for x in targets
    ):
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    if len(set(targets)) != len(targets):
        violations.add("INVALID_ADAPTER_CONFIG")


# =========================================================
# TRAINING MANIFEST
# =========================================================

def verify_training_manifest(
    manifest: Any,
    violations: set[str],
) -> None:

    if not isinstance(manifest, dict):
        violations.add(
            "INVALID_TRAINING_MANIFEST"
        )
        return

    revision = manifest.get(
        "baseRevision"
    )

    if (
        not isinstance(revision, str)
        or HEX40.fullmatch(revision) is None
    ):
        violations.add(
            "MUTABLE_BASE_REVISION"
        )

    for field in MANIFEST_FIELDS:

        if not nonempty_string(
            manifest.get(field)
        ):
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )


# =========================================================
# MODEL ARTIFACT
# =========================================================

def verify_model_artifact(
    files: dict[str, str],
    manifest: Any,
    violations: set[str],
) -> str | None:

    if "adapter_model.safetensors" not in files:
        return None

    try:
        model_bytes = files[
            "adapter_model.safetensors"
        ].encode("utf-8")
    except UnicodeEncodeError:
        return None

    actual = sha256_bytes(model_bytes)

    if isinstance(manifest, dict):

        claimed = manifest.get(
            "modelArtifactDigest"
        )

        if (
            isinstance(claimed, str)
            and claimed != actual
        ):
            violations.add(
                "MODEL_ARTIFACT_MISMATCH"
            )

    return actual


# =========================================================
# EVALUATION ARTIFACT
# =========================================================

def verify_evaluation_artifact(
    files: dict[str, str],
    manifest: Any,
    violations: set[str],
) -> str | None:

    if "evaluation.json" not in files:
        return None

    try:
        evaluation_bytes = files[
            "evaluation.json"
        ].encode("utf-8")
    except UnicodeEncodeError:
        return None

    actual = sha256_bytes(
        evaluation_bytes
    )

    if isinstance(manifest, dict):

        claimed = manifest.get(
            "evaluationArtifactDigest"
        )

        if (
            isinstance(claimed, str)
            and claimed != actual
        ):
            violations.add(
                "EVALUATION_ARTIFACT_MISMATCH"
            )

    return actual


# =========================================================
# EVALUATION
# =========================================================

def valid_score(value: Any) -> bool:

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        number = float(value)
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return False

    return (
        math.isfinite(number)
        and 0 <= number <= 1
    )


def verify_evaluation(
    evaluation: Any,
    actual_model_digest: str | None,
    required_slices: list[str],
    violations: set[str],
) -> None:

    if not isinstance(evaluation, dict):
        violations.add(
            "INVALID_EVALUATION"
        )
        return

    # Evaluation must bind to the actual model.
    claimed_model = evaluation.get(
        "modelArtifactDigest"
    )

    if (
        not isinstance(claimed_model, str)
        or actual_model_digest is None
        or claimed_model != actual_model_digest
    ):
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )

    # Aggregate.
    if "aggregate" not in evaluation:
        violations.add(
            "INVALID_AGGREGATE"
        )
    elif not valid_score(
        evaluation["aggregate"]
    ):
        violations.add(
            "INVALID_AGGREGATE"
        )

    # Required slices.
    slices = evaluation.get("slices")

    if not isinstance(slices, dict):

        for name in required_slices:
            violations.add(
                f"MISSING_SLICE:{name}"
            )

        return

    for name in required_slices:

        if name not in slices:
            violations.add(
                f"MISSING_SLICE:{name}"
            )
            continue

        if not valid_score(
            slices[name]
        ):
            violations.add(
                f"SLICE_RANGE:{name}"
            )


# =========================================================
# MODEL CARD
# =========================================================

CARD_PREFIX = "<!-- tds-model-card "
CARD_END = "-->"


def find_model_cards(
    readme: str,
) -> list[Any]:

    cards = []
    position = 0

    while True:

        start = readme.find(
            CARD_PREFIX,
            position,
        )

        if start == -1:
            break

        payload_start = (
            start + len(CARD_PREFIX)
        )

        end = readme.find(
            CARD_END,
            payload_start,
        )

        if end == -1:

            # One unfinished marker.
            cards.append(None)
            break

        payload = readme[
            payload_start:end
        ]

        # Literal marker has one space before -->.
        if payload.endswith(" "):
            payload = payload[:-1]

        try:
            cards.append(
                json.loads(payload)
            )
        except json.JSONDecodeError:
            cards.append(None)

        position = end + len(CARD_END)

    return cards


def verify_model_card(
    readme: str,
    manifest: Any,
    policy: dict[str, Any],
    violations: set[str],
) -> None:

    cards = find_model_cards(readme)

    if len(cards) == 0:
        violations.add(
            "MISSING_MODEL_CARD"
        )
        return

    if len(cards) > 1:
        violations.add(
            "MODEL_CARD_COUNT"
        )
        return

    card = cards[0]

    if not isinstance(card, dict):
        violations.add(
            "INVALID_MODEL_CARD"
        )
        return

    if not isinstance(manifest, dict):
        violations.add(
            "MODEL_CARD_MISMATCH"
        )
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get(
            "baseRevision"
        ),
        "datasetDigest": manifest.get(
            "datasetDigest"
        ),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get(
            "intendedUse"
        ),
        "limitations": policy.get(
            "limitations"
        ),
    }

    for field, value in expected.items():

        if card.get(field) != value:
            violations.add(
                "MODEL_CARD_MISMATCH"
            )
            break


# =========================================================
# ENDPOINT
# =========================================================

@app.post("/verify-bundle")
async def verify_bundle(
    body: Any = Body(...),
):

    # -----------------------------------------------------
    # INPUT
    # -----------------------------------------------------

    if not valid_request(body):

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    policy = body["policy"]
    files = body["files"]

    violations: set[str] = set()

    # -----------------------------------------------------
    # REQUIRED FILES
    # -----------------------------------------------------

    check_required_files(
        files,
        violations,
    )

    # -----------------------------------------------------
    # UTF-8
    # -----------------------------------------------------

    check_utf8(
        files,
        violations,
    )

    # -----------------------------------------------------
    # EXTRAS / UNSAFE
    # -----------------------------------------------------

    check_extra_files(
        files,
        violations,
    )

    # -----------------------------------------------------
    # JSON
    # -----------------------------------------------------

    inventory = parse_json(
        files,
        "inventory.json",
        violations,
    )

    adapter_config = parse_json(
        files,
        "adapter_config.json",
        violations,
    )

    training_manifest = parse_json(
        files,
        "training_manifest.json",
        violations,
    )

    evaluation = parse_json(
        files,
        "evaluation.json",
        violations,
    )

    # -----------------------------------------------------
    # INVENTORY
    # -----------------------------------------------------

    inventory_digest = verify_inventory(
        files,
        inventory,
        violations,
    )

    # -----------------------------------------------------
    # CONFIG
    # -----------------------------------------------------

    verify_adapter_config(
        adapter_config,
        violations,
    )

    # -----------------------------------------------------
    # MANIFEST
    # -----------------------------------------------------

    verify_training_manifest(
        training_manifest,
        violations,
    )

    # -----------------------------------------------------
    # MODEL HASH
    # -----------------------------------------------------

    model_digest = verify_model_artifact(
        files,
        training_manifest,
        violations,
    )

    # -----------------------------------------------------
    # EVALUATION HASH
    # -----------------------------------------------------

    verify_evaluation_artifact(
        files,
        training_manifest,
        violations,
    )

    # -----------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------

    verify_evaluation(
        evaluation,
        model_digest,
        policy["requiredSlices"],
        violations,
    )

    # -----------------------------------------------------
    # MODEL CARD
    # -----------------------------------------------------

    if "README.md" in files:

        try:
            files["README.md"].encode("utf-8")

            verify_model_card(
                files["README.md"],
                training_manifest,
                policy,
                violations,
            )

        except UnicodeEncodeError:

            violations.add(
                "INVALID_FILE:README.md"
            )

    # -----------------------------------------------------
    # SORT + DEDUPLICATE
    # -----------------------------------------------------

    final_violations = sorted(
        set(violations),
        key=lambda x: x.encode("utf-8"),
    )

    decision = (
        "admit"
        if not final_violations
        else "reject"
    )

    # EXACT response shape.
    return {
        "decision": decision,
        "violations": final_violations,
        "inventoryDigest": inventory_digest,
    }