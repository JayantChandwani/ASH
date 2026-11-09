"""Grow a shared knowledge graph one client at a time and log it per round.

Each round one more client joins and shares a few facts in its own words:

    A  drone CONNECTED_TO battery
    B  highway CONNECTED_TO objective
    C  power_cell CONNECTED_TO uav, uav CONNECTED_TO street  (synonyms of A's and B's words)
    D  rotorcraft CONNECTED_TO highway                       (a synonym nobody used yet)
    E  trombone CONNECTED_TO goal                            (an unrelated word)

    conda run -n qmul python experiments/kg_log_example.py --log-kg

writes ``outputs/kg_log.jsonl`` (change it with ``--kg-log-path``). Without
``--log-kg`` nothing is written. Open ``frontend/kg_viewer.html`` and choose
the file. Needs ollama with ``nomic-embed-text`` running.
"""
import argparse
from pathlib import Path

import torch
from syn_alignment import encode_fn

from ash.global_alignment import AlignmentClient, AlignmentConfig, AlignmentServer
from ash.kg import KGLog, KGStore, Triple

JOINING = [
    ("A", [("drone", "CONNECTED_TO", "battery")]),
    ("B", [("highway", "CONNECTED_TO", "objective")]),
    ("C", [("power_cell", "CONNECTED_TO", "uav"), ("uav", "CONNECTED_TO", "street")]),
    ("D", [("rotorcraft", "CONNECTED_TO", "highway")]),
    ("E", [("trombone", "CONNECTED_TO", "goal")]),
]


def run_round(server: AlignmentServer, clients: list[AlignmentClient]) -> None:
    server.aggregate([client.send() for client in clients])
    frame = server.broadcast()
    for client in clients:
        client.receive(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-kg", action="store_true",
                        help="write the knowledge graph after every round")
    parser.add_argument("--kg-log-path", default="outputs/kg_log.jsonl")
    args = parser.parse_args()

    kg_log = KGLog(Path(args.kg_log_path), enabled=args.log_kg)
    torch.manual_seed(0)
    server = AlignmentServer(AlignmentConfig(attach_distance=0.4))
    clients: list[AlignmentClient] = []

    for round_id, (name, facts) in enumerate(JOINING):
        clients.append(AlignmentClient(name, KGStore(), encode_fn))
        clients[-1].record([Triple(*fact) for fact in facts], [])
        run_round(server, clients)
        graphs = {"global": server, **{client.name: client.store for client in clients}}
        kg_log.log_round(round_id, graphs)
        print(f"round {round_id}: {name} joined -> {len(server.concepts.slots)} slots, "
              f"{len(server.labeled_triples())} shared facts")

    print("\nshared graph:")
    print(KGStore(server.labeled_triples()))
    print("disputed:", server.disputed() or "none", "| overruled:", server.overruled)
    print("\nclient E's own graph:")
    print(clients[-1].store)


if __name__ == "__main__":
    main()
