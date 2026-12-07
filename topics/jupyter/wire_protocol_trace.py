# wire_protocol_trace.py
# Models the Jupyter Messaging Wire Protocol (v5.3/v5.4) across the 5 ZeroMQ
# channels (Shell, IOPub, Stdin, Control, Heartbeat), including real <IDS|MSG>
# multipart frames, HMAC-SHA256 verification, and Control-channel queue bypass.
import hashlib
import hmac
import json

DELIMITER = b"<IDS|MSG>"
SESSION_KEY = b"a1b2c3d4-demo-connection-key"
PROTOCOL_VERSION = "5.4"


def sign_frames(key: bytes, parts: list[bytes]) -> bytes:
    """Compute Jupyter's HMAC-SHA256 signature over [header, parent, metadata, content]."""
    mac = hmac.new(key, digestmod=hashlib.sha256)
    for part in parts:
        mac.update(part)
    return mac.hexdigest().encode("ascii")


def encode_wire_message(
    ident: bytes,
    msg_id: str,
    msg_type: str,
    content: dict,
    parent_header: dict | None = None,
) -> list[bytes]:
    """Pack a multipart Jupyter ZMQ wire message with <IDS|MSG> delimiter and HMAC."""
    header = {
        "msg_id": msg_id,
        "session": "sess-01",
        "username": "learner",
        "date": "2026-12-04T00:00:00Z",
        "msg_type": msg_type,
        "version": PROTOCOL_VERSION,
    }
    parent = parent_header or {}
    metadata: dict = {}
    body = [
        json.dumps(header, sort_keys=True).encode("utf-8"),
        json.dumps(parent, sort_keys=True).encode("utf-8"),
        json.dumps(metadata, sort_keys=True).encode("utf-8"),
        json.dumps(content, sort_keys=True).encode("utf-8"),
    ]
    sig = sign_frames(SESSION_KEY, body)
    return [ident, DELIMITER, sig] + body


def verify_wire_message(frames: list[bytes], key: bytes) -> tuple[bool, dict, dict, dict]:
    """Verify the HMAC-SHA256 frame and unpack header, parent_header, and content."""
    delim_idx = frames.index(DELIMITER)
    sig = frames[delim_idx + 1]
    body = frames[delim_idx + 2 : delim_idx + 6]
    expected = sign_frames(key, body)
    valid = hmac.compare_digest(sig, expected)
    header = json.loads(body[0].decode("utf-8"))
    parent = json.loads(body[1].decode("utf-8"))
    content = json.loads(body[3].decode("utf-8"))
    return valid, header, parent, content


if __name__ == "__main__":
    print("=== PART 1: MULTIPART ZMQ WIRE FRAME & HMAC-SHA256 CHECK ===")
    req_frames = encode_wire_message(
        ident=b"browser-ws-01",
        msg_id="req-001",
        msg_type="execute_request",
        content={"code": 'x = 6 * 7\nprint("ready")\nx', "silent": False, "store_history": True},
    )
    ok_clean, hdr, _, cnt = verify_wire_message(req_frames, SESSION_KEY)
    tampered = list(req_frames)
    tampered[-1] = tampered[-1].replace(b"6 * 7", b"6 * 8")
    ok_tampered, _, _, _ = verify_wire_message(tampered, SESSION_KEY)

    print(f"Frame count     : {len(req_frames)} frames ([ident, <IDS|MSG>, hmac, header, parent, meta, content])")
    print(f"Delimiter frame : {req_frames[1]!r}")
    print(f"HMAC-SHA256     : {req_frames[2].decode('ascii')[:24]}... (64 hex chars)")
    print(f"Clean verify    : {ok_clean} | protocol={hdr['version']} | msg_type={hdr['msg_type']}")
    print(f"Tampered verify : {ok_tampered} (1-byte code edit invalidates signature)")

    print("\n=== PART 2: CELL EXECUTION LIFECYCLE ACROSS CHANNELS ===")
    trace = [
        ("Browser -> Server -> Kernel", "shell", "execute_request", "req-001", "-", "code='x = 6 * 7; print(\"ready\"); x'"),
        ("Kernel -> Server -> Browser", "iopub", "status", "iop-001", "req-001", "execution_state='busy'"),
        ("Kernel -> Server -> Browser", "iopub", "execute_input", "iop-002", "req-001", "execution_count=1"),
        ("Kernel -> Server -> Browser", "iopub", "stream", "iop-003", "req-001", "name='stdout', text='ready\\n'"),
        ("Kernel -> Server -> Browser", "iopub", "execute_result", "iop-004", "req-001", "execution_count=1, text/plain='42'"),
        ("Kernel -> Server -> Browser", "shell", "execute_reply", "rep-001", "req-001", "status='ok', execution_count=1"),
        ("Kernel -> Server -> Browser", "iopub", "status", "iop-005", "req-001", "execution_state='idle'"),
    ]
    row_hdr = f"{'#':>2} {'Direction':<27} {'Channel':<7} {'msg_type':<15} {'parent':<8} {'Payload'}"
    print(row_hdr)
    print("-" * len(row_hdr))
    for step, (direction, ch, mtype, mid, parent, payload) in enumerate(trace, start=1):
        # Verify every hop serializes and authenticates cleanly under protocol 5.4
        parent_hdr = {"msg_id": parent} if parent != "-" else {}
        frames = encode_wire_message(b"browser-ws-01", mid, mtype, {"summary": payload}, parent_hdr)
        valid, _, _, _ = verify_wire_message(frames, SESSION_KEY)
        assert valid
        print(f"{step:>2} {direction:<27} {ch:<7} {mtype:<15} {parent:<8} {payload}")

    print("\n=== PART 3: WHY 5 CHANNELS? (CONTROL BYPASS, STDIN, HEARTBEAT) ===")
    shell_queue = ["req-002 (running 10-min loop)", "req-003 (queued)", "req-004 (queued)"]
    control_queue: list[str] = []
    print(f"Shell channel backlog   : {len(shell_queue)} requests -> {shell_queue}")
    print(f"Control channel backlog : {len(control_queue)} requests -> interrupt_request / shutdown_request waits behind 0 jobs")
    print("Stdin channel (ROUTER/DEALER)   : Kernel sends input_request -> Browser prompts user -> input_reply")
    print("Heartbeat channel (REP/REQ)     : Server sends ping bytes -> Kernel echoes immediately (detects dead/frozen kernel)")
