import hashlib, hmac, json, os, socket, sys, threading, pathlib
os.environ.setdefault("ENV_HMAC_SIGNING_KEY", "test-only-key")
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
from quantum_distributed_streamer import QuantumDistributedStreamer
import mathin

def _serve_once(streamer, verify=True):
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    def handle():
        conn, addr = srv.accept()
        streamer._process_stream_client(conn, addr, verify, False)
        srv.close()
    threading.Thread(target=handle, daemon=True).start()
    return port

def test_loopback_signed_roundtrip_and_bad_sig_rejected():
    s = QuantumDistributedStreamer()
    payload = "hello-payload"
    sig = hmac.new(s.secret_bytes, payload.encode(), hashlib.sha256).hexdigest()
    out = s.stream_package_to_remote("127.0.0.1", _serve_once(s),
        {"X-Payload-Signature-SHA256": sig}, payload)
    assert out["remote_ack"]["status"] == "ACK"
    bad = s.stream_package_to_remote("127.0.0.1", _serve_once(s),
        {"X-Payload-Signature-SHA256": "0" * 64}, payload)
    assert bad["remote_ack"]["status"] == "REJECTED"

def test_mathin_deterministic_and_defaults_fail_closed():
    import inspect
    sig = inspect.signature(QuantumDistributedStreamer.launch_ingress_node)
    assert sig.parameters["verify_sig"].default is True
    assert sig.parameters["interface"].default == "127.0.0.1"
    ev1 = mathin.execute_ga_bayesian_pipeline(
        tx_id="tx_1001", prior=0.5, p_true=0.8, p_false=0.2, fib_n=6,
        input_vector=mathin.Vector3D(1.0, 0.0, 0.0),
        bivector_plane=mathin.Multivector.bivector(1.0, 0.0, 0.0))
    t1 = mathin.emit_execution_telemetry("run_1", "2026-07-25T21:32:00Z", [ev1])
    t2 = mathin.emit_execution_telemetry("run_1", "2026-07-25T21:32:00Z", [ev1])
    h = t1["telemetry_metadata"]["execution_hash"]
    assert h == t2["telemetry_metadata"]["execution_hash"] and len(h) == 64
    src = pathlib.Path(__file__).parents[2].joinpath(
        "quantum_distributed_streamer.py").read_text()
    assert "storage_target_string" not in src
