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

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

MANIFEST_REQUIRED_FIELDS = [
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
]


# =========================================================
# Helpers
# =========================================================

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utf8_bytes(value: str) -> bytes:
    return value.encode("utf-8")


def compact_json_bytes(value: Any) -> bytes:
    """
    Exact compact JSON serialization:
      - no spaces after separators
      - UTF-8
      - Unicode characters are not escaped
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def utf8_sort_key(value: str) -> bytes:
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
# Input validation
# =========================================================

def valid_input(body: Any) -> bool:

    if not isinstance(body, dict):
        return False

    policy = body.get("policy")

    if not isinstance(policy, dict):
        return False

    required_slices = policy.get("requiredSlices")

    if not isinstance(required_slices, list):
        return False

    if len(required_slices) == 0:
        return False

    # Every slice must be a non-empty string.
    if any(
        not isinstance(x, str) or len(x) == 0
        for x in required_slices
    ):
        return False

    # Must be unique.
    if len(set(required_slices)) != len(required_slices):
        return False

    for field in [
        "license",
        "intendedUse",
        "limitations",
    ]:
        if not nonempty_string(policy.get(field)):
            return False

    files = body.get("files")

    if not isinstance(files, dict):
        return False

    # Request says filename -> UTF-8 string.
    for filename, content in files.items():

        if not isinstance(filename, str):
            return False

        if not isinstance(content, str):
            return False

        # Python strings can contain surrogate characters that
        # cannot be encoded as UTF-8.
        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            # This is a bundle/file problem rather than malformed
            # request structure, so let verification handle it.
            pass

    return True


# =========================================================
# UTF-8 validation
# =========================================================

def validate_file_encoding(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for filename, content in files.items():

        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            violations.add(f"INVALID_FILE:{filename}")


# =========================================================
# Required files
# =========================================================

def check_required_files(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for filename in REQUIRED_FILES:

        if filename not in files:
            violations.add(f"MISSING_FILE:{filename}")


# =========================================================
# Unsafe weights / extra files
# =========================================================

def check_extra_and_unsafe_files(
    files: dict[str, str],
    violations: set[str],
) -> None:

    for filename in files:

        if filename not in REQUIRED_FILES:
            violations.add("UNTRACKED_FILE")

        lower = filename.lower()

        if lower.endswith(UNSAFE_EXTENSIONS):
            violations.add("UNSAFE_WEIGHTS")


# =========================================================
# JSON parser
# =========================================================

def parse_json_file(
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

def recompute_inventory(
    files: dict[str, str],
    violations: set[str],
) -> list[dict[str, Any]]:

    entries = []

    for filename in files:

        # inventory.json does not list itself.
        if filename == "inventory.json":
            continue

        content = files[filename]

        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError:
            violations.add(f"INVALID_FILE:{filename}")
            continue

        entries.append(
            {
                "name": filename,
                "bytes": len(data),
                "sha256": sha256(data),
            }
        )

    # IMPORTANT:
    # Sort by UTF-8 bytes of filename.
    entries.sort(
        key=lambda entry: utf8_sort_key(entry["name"])
    )

    return entries


def verify_inventory(
    files: dict[str, str],
    supplied_inventory: Any,
    violations: set[str],
) -> str:

    # Always construct the authoritative inventory ourselves.
    expected_inventory = recompute_inventory(
        files,
        violations,
    )

    # Inventory itself must be an array.
    if not isinstance(supplied_inventory, list):

        violations.add("INVENTORY_MISMATCH")

    else:

        # Every inventory entry must have EXACTLY these keys
        # and in EXACTLY this order.
        structure_ok = True

        for entry in supplied_inventory:

            if not isinstance(entry, dict):
                structure_ok = False
                break

            if list(entry.keys()) != [
                "name",
                "bytes",
                "sha256",
            ]:
                structure_ok = False
                break

            if not isinstance(entry["name"], str):
                structure_ok = False
                break

            if (
                not isinstance(entry["bytes"], int)
                or isinstance(entry["bytes"], bool)
                or entry["bytes"] < 0
            ):
                structure_ok = False
                break

            if (
                not isinstance(entry["sha256"], str)
                or HEX64_RE.fullmatch(entry["sha256"]) is None
                or entry["sha256"] != entry["sha256"].lower()
            ):
                structure_ok = False
                break

        if not structure_ok:
            violations.add("INVENTORY_MISMATCH")

        # Exact comparison checks:
        # - files
        # - order
        # - byte counts
        # - hashes
        # - duplicate entries
        # - missing entries
        if supplied_inventory != expected_inventory:
            violations.add("INVENTORY_MISMATCH")

    # inventoryDigest is based on the EXACT compact JSON of
    # our recomputed inventory.
    inventory_bytes = compact_json_bytes(
        expected_inventory
    )

    return sha256(inventory_bytes)


# =========================================================
# Adapter config
# =========================================================

def verify_adapter_config(
    config: Any,
    violations: set[str],
) -> None:

    if not isinstance(config, dict):
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    if not safe_positive_integer(config.get("r")):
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
# Training manifest
# =========================================================

def verify_training_manifest(
    manifest: Any,
    violations: set[str],
) -> None:

    if not isinstance(manifest, dict):
        violations.add("INVALID_TRAINING_MANIFEST")
        return

    base_revision = manifest.get("baseRevision")

    if (
        not isinstance(base_revision, str)
        or HEX40_RE.fullmatch(base_revision) is None
    ):
        violations.add("MUTABLE_BASE_REVISION")

    for field in MANIFEST_REQUIRED_FIELDS:

        if not nonempty_string(manifest.get(field)):
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )


# =========================================================
# Artifact hashes
# =========================================================

def calculate_model_digest(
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

    actual_digest = sha256(model_bytes)

    if isinstance(manifest, dict):

        claimed = manifest.get(
            "modelArtifactDigest"
        )

        if (
            isinstance(claimed, str)
            and claimed != actual_digest
        ):
            violations.add(
                "MODEL_ARTIFACT_MISMATCH"
            )

    return actual_digest


def calculate_evaluation_digest(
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

    actual_digest = sha256(evaluation_bytes)

    if isinstance(manifest, dict):

        claimed = manifest.get(
            "evaluationArtifactDigest"
        )

        if (
            isinstance(claimed, str)
            and claimed != actual_digest
        ):
            violations.add(
                "EVALUATION_ARTIFACT_MISMATCH"
            )

    return actual_digest


# =========================================================
# Evaluation
# =========================================================

def finite_0_to_1(value: Any) -> bool:

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False

    return (
        math.isfinite(number)
        and 0 <= number <= 1
    )


def verify_evaluation(
    evaluation: Any,
    model_digest: str | None,
    required_slices: list[str],
    violations: set[str],
) -> None:

    if not isinstance(evaluation, dict):
        violations.add("INVALID_EVALUATION")
        return

    # Evaluation must bind to the actual model.
    evaluation_model_digest = evaluation.get(
        "modelArtifactDigest"
    )

    if (
        not isinstance(evaluation_model_digest, str)
        or model_digest is None
        or evaluation_model_digest != model_digest
    ):
        violations.add("EVALUATION_DIGEST_MISMATCH")

    # Aggregate.
    if "aggregate" not in evaluation:
        violations.add("INVALID_AGGREGATE")

    elif not finite_0_to_1(
        evaluation["aggregate"]
    ):
        violations.add("INVALID_AGGREGATE")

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

        if not finite_0_to_1(slices[name]):
            violations.add(
                f"SLICE_RANGE:{name}"
            )


# =========================================================
# MODEL CARD
# =========================================================

CARD_PREFIX = "<!-- tds-model-card "
CARD_END = "-->"


def extract_model_cards(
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
            cards.append(None)
            break

        payload = readme[
            payload_start:end
        ]

        # The literal marker has a space before -->.
        if payload.endswith(" "):
            payload = payload[:-1]

        try:
            parsed = json.loads(payload)
            cards.append(parsed)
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

    cards = extract_model_cards(readme)

    # No marker.
    if len(cards) == 0:
        violations.add("MISSING_MODEL_CARD")
        return

    # More than one marker.
    if len(cards) > 1:
        violations.add("MODEL_CARD_COUNT")
        return

    card = cards[0]

    # Malformed JSON or non-object.
    if not isinstance(card, dict):
        violations.add("INVALID_MODEL_CARD")
        return

    if not isinstance(manifest, dict):
        violations.add("MODEL_CARD_MISMATCH")
        return

    comparisons = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for field, expected in comparisons.items():

        if card.get(field) != expected:
            violations.add("MODEL_CARD_MISMATCH")
            break


# =========================================================
# ENDPOINT
# =========================================================

@app.post("/verify-bundle")
async def verify_bundle(
    body: Any = Body(...),
):

    # -----------------------------------------------------
    # Invalid request
    # -----------------------------------------------------

    if not valid_input(body):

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
    # Required files
    # -----------------------------------------------------

    check_required_files(
        files,
        violations,
    )

    # -----------------------------------------------------
    # UTF-8
    # -----------------------------------------------------

    validate_file_encoding(
        files,
        violations,
    )

    # -----------------------------------------------------
    # Extra / unsafe
    # -----------------------------------------------------

    check_extra_and_unsafe_files(
        files,
        violations,
    )

    # -----------------------------------------------------
    # Parse JSON
    # -----------------------------------------------------

    inventory = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    adapter_config = parse_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    training_manifest = parse_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    evaluation = parse_json_file(
        files,
        "evaluation.json",
        violations,
    )

    # -----------------------------------------------------
    # Inventory
    # -----------------------------------------------------

    inventory_digest = verify_inventory(
        files,
        inventory,
        violations,
    )

    # -----------------------------------------------------
    # Adapter config
    # -----------------------------------------------------

    verify_adapter_config(
        adapter_config,
        violations,
    )

    # -----------------------------------------------------
    # Training manifest
    # -----------------------------------------------------

    verify_training_manifest(
        training_manifest,
        violations,
    )

    # -----------------------------------------------------
    # Model artifact
    # -----------------------------------------------------

    model_digest = calculate_model_digest(
        files,
        training_manifest,
        violations,
    )

    # -----------------------------------------------------
    # Evaluation artifact
    # -----------------------------------------------------

    evaluation_digest = calculate_evaluation_digest(
        files,
        training_manifest,
        violations,
    )

    # Prevent unused-variable lint warnings while keeping
    # the calculated artifact digest explicit.
    _ = evaluation_digest

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    verify_evaluation(
        evaluation,
        model_digest,
        policy["requiredSlices"],
        violations,
    )

    # -----------------------------------------------------
    # Model card
    # -----------------------------------------------------

    if "README.md" in files:

        readme = files["README.md"]

        try:
            readme.encode("utf-8")

            verify_model_card(
                readme,
                training_manifest,
                policy,
                violations,
            )

        except UnicodeEncodeError:
            violations.add(
                "INVALID_FILE:README.md"
            )

    # -----------------------------------------------------
    # Sort + deduplicate by UTF-8 bytes
    # -----------------------------------------------------

    final_violations = sorted(
        set(violations),
        key=lambda x: x.encode("utf-8"),
    )

    decision = (
        "admit"
        if len(final_violations) == 0
        else "reject"
    )

    # EXACT response shape.
    return {
        "decision": decision,
        "violations": final_violations,
        "inventoryDigest": inventory_digest,
    }