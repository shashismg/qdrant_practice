"""Capstone - an interview flashcard app built on everything from lessons 1-8.

  python flashcards.py ask "why is my filtered search slow?"
  python flashcards.py ask "tuning" --topic indexing --max-difficulty 2 -k 5
  python flashcards.py quiz                 # 5 random cards
  python flashcards.py quiz --topic quantization -n 3
  python flashcards.py topics
  python flashcards.py rebuild              # after editing data/cards.json

Where each lesson shows up
  ask    -> hybrid search (L4) with payload filters (L3) in one Query API call
  quiz   -> random sampling (L7); when you miss a card, the next one is picked
            with the recommend query (L7) using your misses as positive examples
  topics -> facet counts (L3)
"""

import argparse
import textwrap

from qdrant_client import models

from common import build_cards_collection, embed, get_client, sparse_query

COLLECTION = "flashcards"


def ensure_collection(client, rebuild: bool = False) -> None:
    if rebuild or not client.collection_exists(COLLECTION):
        build_cards_collection(client, COLLECTION, hybrid=True)
        client.create_payload_index(COLLECTION, "topic", models.PayloadSchemaType.KEYWORD)
        client.create_payload_index(COLLECTION, "difficulty", models.PayloadSchemaType.INTEGER)


def make_filter(topic: str | None, max_difficulty: int | None, exclude_ids: list[int] | None = None):
    must, must_not = [], []
    if topic:
        must.append(models.FieldCondition(key="topic", match=models.MatchValue(value=topic)))
    if max_difficulty:
        must.append(models.FieldCondition(key="difficulty", range=models.Range(lte=max_difficulty)))
    if exclude_ids:
        must_not.append(models.HasIdCondition(has_id=exclude_ids))
    return models.Filter(must=must, must_not=must_not) if must or must_not else None


def print_card(p, show_answer: bool = True) -> None:
    c = p.payload
    print(f"\n#{p.id} [{c['topic']} | difficulty {c['difficulty']}]")
    print(textwrap.fill(f"Q: {c['question']}", 86, subsequent_indent="   "))
    if show_answer:
        print(textwrap.fill(f"A: {c['answer']}", 86, subsequent_indent="   "))


def cmd_ask(client, args) -> None:
    flt = make_filter(args.topic, args.max_difficulty)
    hits = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=embed([args.query])[0], using="dense", limit=20, filter=flt),
            models.Prefetch(query=sparse_query(args.query), using="sparse", limit=20, filter=flt),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=args.k,
    ).points
    if not hits:
        print("No cards match those filters.")
    for p in hits:
        print_card(p)


def next_card(client, args, seen: list[int], missed: list[int]):
    flt = make_filter(args.topic, args.max_difficulty, exclude_ids=seen)
    if missed:
        # Adaptive: drill cards similar to the ones just missed.
        query, using = models.RecommendQuery(recommend=models.RecommendInput(positive=missed[-3:])), "dense"
    else:
        query, using = models.SampleQuery(sample=models.Sample.RANDOM), None
    points = client.query_points(COLLECTION, query=query, using=using, query_filter=flt, limit=1).points
    return points[0] if points else None


def cmd_quiz(client, args) -> None:
    seen, missed, correct = [], [], 0
    print("Answer out loud, press Enter to reveal, then mark yourself. Ctrl+C to stop.")
    try:
        for i in range(args.n):
            card = next_card(client, args, seen, missed)
            if card is None:
                print("\nNo more cards match.")
                break
            seen.append(card.id)
            why = " (similar to one you missed)" if missed else ""
            print(f"\n----- card {i + 1}/{args.n}{why}")
            print_card(card, show_answer=False)
            input("   [Enter to reveal] ")
            print(textwrap.fill(f"A: {card.payload['answer']}", 86, subsequent_indent="   "))
            if input("   Did you get it? [y/n] ").strip().lower().startswith("y"):
                correct += 1
            else:
                missed.append(card.id)
    except (KeyboardInterrupt, EOFError):
        print()
    print(f"\nScore: {correct}/{len(seen)}")
    if missed:
        print("Review these:", ", ".join(f"#{i}" for i in missed))


def cmd_topics(client, args) -> None:
    for hit in client.facet(COLLECTION, key="topic", limit=50).hits:
        print(f"  {hit.value:<14} {hit.count} cards")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qdrant interview flashcards")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_filters(p):
        p.add_argument("--topic")
        p.add_argument("--max-difficulty", type=int, choices=[1, 2, 3])

    ask = sub.add_parser("ask", help="hybrid search over the cards")
    ask.add_argument("query")
    ask.add_argument("-k", type=int, default=3)
    add_filters(ask)
    quiz = sub.add_parser("quiz", help="interactive adaptive quiz")
    quiz.add_argument("-n", type=int, default=5)
    add_filters(quiz)
    sub.add_parser("topics", help="list topics and card counts")
    sub.add_parser("rebuild", help="re-create the collection from data/cards.json")

    args = parser.parse_args()
    client = get_client()
    ensure_collection(client, rebuild=args.cmd == "rebuild")
    if args.cmd == "rebuild":
        print(f"Rebuilt {COLLECTION!r}: {client.count(COLLECTION, exact=True).count} cards")
    else:
        {"ask": cmd_ask, "quiz": cmd_quiz, "topics": cmd_topics}[args.cmd](client, args)


if __name__ == "__main__":
    main()
