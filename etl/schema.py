import math
from typing import Optional, Any, Dict
from pydantic import BaseModel, Field, ValidationError, field_validator, ConfigDict


class NetworkFlow(BaseModel):
    """
    Pydantic schema for network flow records.
    Directly satisfies PRD Section 3.4.
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    flow_id: Optional[str] = None
    destination_port: int = Field(0, ge=0, le=65535)
    flow_duration: int = Field(0, ge=0)
    total_fwd_packets: int = Field(0, ge=0)
    total_backward_packets: int = Field(0, ge=0)
    packet_length_mean: float = Field(0.0, ge=0)
    flow_bytes_s: float = Field(0.0)
    flow_packets_s: float = Field(0.0)
    label: str
    is_attack: int = Field(0, ge=0, le=1)

    @field_validator("flow_bytes_s", "flow_packets_s", mode="before")
    @classmethod
    def clean_inf_and_nan(cls, v: Any) -> float:
        if v is None:
            return 0.0
        try:
            val = float(v)
            if math.isnan(val) or math.isinf(val):
                return 0.0
            return val
        except (ValueError, TypeError):
            return 0.0

    @field_validator("destination_port", mode="before")
    @classmethod
    def coerce_destination_port(cls, v: Any) -> int:
        try:
            return int(float(v))
        except (ValueError, TypeError):
            return 0

    @field_validator("flow_duration", "total_fwd_packets", "total_backward_packets", mode="before")
    @classmethod
    def coerce_int_field(cls, v: Any) -> int:
        try:
            return int(float(v))
        except (ValueError, TypeError):
            return 0

    @field_validator("packet_length_mean", mode="before")
    @classmethod
    def coerce_float_field(cls, v: Any) -> float:
        try:
            val = float(v)
            if math.isnan(val) or math.isinf(val):
                return 0.0
            return val
        except (ValueError, TypeError):
            return 0.0


def validate_records(records: list[Dict[str, Any]]) -> tuple[list[Dict[str, Any]], int]:
    """
    Validates a list of dictionaries against NetworkFlow model.
    Returns (valid_records, invalid_count).
    """
    valid = []
    invalid_count = 0
    for record in records:
        try:
            flow = NetworkFlow(**record)
            valid.append(flow.model_dump())
        except Exception:
            invalid_count += 1
    return valid, invalid_count


def demo_rejected_record() -> dict:
    """
    Demonstrates live Pydantic schema validation failure using a deliberately
    malformed network flow record without raising an unhandled exception.
    """
    malformed_record = {
        "flow_id": "demo-rejected-001",
        "destination_port": 70000,
        "flow_duration": -15,
        "total_fwd_packets": -4,
        "total_backward_packets": 10,
        "packet_length_mean": -25.5,
        "flow_bytes_s": 1024.0,
        "flow_packets_s": 12.5,
        "label": "DDoS",
        "is_attack": 3,
    }

    print("==================================================")
    print("Pydantic Live Rejected-Record Validation Demo")
    print("==================================================")
    print(f"Input record: {malformed_record}")

    try:
        NetworkFlow.model_validate(malformed_record)
    except ValidationError as exc:
        errors = []
        print(f"\n[REJECTED] Caught ValidationError with {exc.error_count()} field error(s):")
        for err in exc.errors():
            field_name = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "")
            bad_val = err.get("input")
            print(f"  - {field_name}: {msg} (received: {bad_val!r})")
            errors.append({
                "field": field_name,
                "message": msg,
                "input": bad_val,
                "type": err.get("type", ""),
            })
        print("==================================================")
        return {
            "rejected": True,
            "input_record": malformed_record,
            "error_count": len(errors),
            "errors": errors,
        }

    print("[UNEXPECTED] Record passed validation without errors.")
    print("==================================================")
    return {
        "rejected": False,
        "input_record": malformed_record,
        "error_count": 0,
        "errors": [],
    }