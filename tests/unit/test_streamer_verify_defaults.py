"""Signature verification must default ON; disabling needs explicit opt-out."""
import inspect
import os
import socket
import sys
import threading
import pathlib

os.environ.setdefault("ENV_HMAC_SIGNING_KEY", "test-only-key")
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

import quantum_distributed_streamer as qds
from quantum_distributed_streamer import QuantumDistributedStreamer


def test_param_defaults_verify_true():
    launch = inspect.signature(QuantumDistributedStreamer.launch_ingress_node)
    assert launch.parameters["verify_sig"].default is True
    process = inspect.signature(QuantumDistributedStreamer._process_stream_client)
    assert process.parameters["verify_sig"].default is True


def test_cli_no_verify_defaults_false_and_flag_opts_out():
    parser = qds.build_parser()
    assert parser.parse_args(["ingress"]).no_verify is False
    assert parser.parse_args(["ingress", "--no-verify"]).no_verify is True


def test_resolve_verify_sig_defaults_true():
    assert qds.resolve_verify_sig(env={}) is True
    assert qds.resolve_verify_sig(no_verify_flag=False, env={}) is True
    assert qds.resolve_verify_sig(no_verify_flag=True, env={}) is False


def test_env_opt_out_requires_clear_affirmative_value():
    name = qds.ALLOW_UNVERIFIED_SIGNATURES_ENV
    assert name == "QUANTUM_STREAMER_ALLOW_UNVERIFIED_SIGNATURES"
    for value in ("1", "true", "TRUE", "yes"):
        assert qds.resolve_verify_sig(env={name: value}) is False
    for value in ("", "0", "false", "no", "off", "anything"):
        assert qds.resolve_verify_sig(env={name: value}) is True


def test_unsigned_payload_rejected_when_verify_arg_omitted():
    streamer = QuantumDistributedStreamer()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def handle():
        conn, addr = srv.accept()
        streamer._process_stream_client(conn, addr)  # verify_sig omitted
        srv.close()

    threading.Thread(target=handle, daemon=True).start()
    out = streamer.stream_package_to_remote("127.0.0.1", port, {}, "unsigned")
    assert out["remote_ack"]["status"] == "REJECTED"
