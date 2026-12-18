"""Hand-by-hand blackjack engine: plays out full rounds (including splits and
doubles) against a live, depleting shoe using basic strategy, and records the
true count at bet time alongside the round's net result.

The per-hand play logic is inherently sequential (each draw depends on the
depleting shoe and on the outcome of the previous decision), so it's kept as
plain Python. The heavy numerical lifting -- aggregating millions of results
into edge/variance-by-count tables, and simulating bankroll paths for the
Kelly/risk-of-ruin analysis -- is vectorized in analysis.py and kelly.py.
"""

import numpy as np
import pandas as pd

from .hand import hand_total, is_blackjack, is_bust
from .rules import Rules
from .shoe import Shoe
from .strategy import decide_action


def play_dealer(cards: list[int], shoe: Shoe, rules: Rules) -> list[int]:
    while True:
        total, soft = hand_total(cards)
        if total > 21:
            return cards
        if total < 17 or (total == 17 and soft and rules.dealer_hits_soft_17):
            cards = cards + [shoe.draw()]
            continue
        return cards


def _play_hand(
    cards: list[int],
    dealer_up: int,
    shoe: Shoe,
    rules: Rules,
    bet_mult: float,
    from_split: bool,
    is_split_ace: bool,
    hand_count: list[int],
) -> list[dict]:
    while True:
        can_double = len(cards) == 2 and (not from_split or rules.double_after_split)
        is_pair = len(cards) == 2 and cards[0] == cards[1]
        can_split = (
            is_pair
            and hand_count[0] < rules.max_hands
            and (cards[0] != 11 or not from_split or rules.resplit_aces)
        )
        # The split already dealt one card to each ace. Only a legal
        # resplit can continue the hand.
        if is_split_ace:
            action = "P" if can_split else "S"
        else:
            action = decide_action(cards, dealer_up, can_double, can_split)

        if action == "H":
            cards = cards + [shoe.draw()]
            if is_bust(cards):
                return [{"cards": cards, "bet_mult": bet_mult, "busted": True}]
            continue

        if action == "S":
            return [{"cards": cards, "bet_mult": bet_mult, "busted": False}]

        if action == "D":
            cards = cards + [shoe.draw()]
            return [{"cards": cards, "bet_mult": bet_mult * 2, "busted": is_bust(cards)}]

        # action == "P"
        hand_count[0] += 1
        card_val = cards[0]
        is_ace_split = card_val == 11
        hand1 = [card_val, shoe.draw()]
        hand2 = [card_val, shoe.draw()]
        results = []
        results += _play_hand(hand1, dealer_up, shoe, rules, bet_mult, True, is_ace_split, hand_count)
        results += _play_hand(hand2, dealer_up, shoe, rules, bet_mult, True, is_ace_split, hand_count)
        return results


def play_round(shoe: Shoe, rules: Rules, bet_units: float) -> tuple[float, float]:
    """Play one round. Returns (true_count_at_bet, net_result_in_units)."""
    true_count = shoe.true_count

    dealer_up = shoe.draw()
    player_cards = [shoe.draw(), shoe.draw()]
    dealer_cards = [dealer_up, shoe.draw()]

    dealer_bj = is_blackjack(dealer_cards)
    player_bj = is_blackjack(player_cards)
    if dealer_bj or player_bj:
        if dealer_bj and player_bj:
            return true_count, 0.0
        if dealer_bj:
            return true_count, -bet_units
        return true_count, bet_units * rules.blackjack_payout

    hand_count = [1]
    hands = _play_hand(player_cards, dealer_up, shoe, rules, 1.0, False, False, hand_count)

    if all(h["busted"] for h in hands):
        net = -bet_units * sum(h["bet_mult"] for h in hands)
        return true_count, net

    dealer_final = play_dealer(dealer_cards, shoe, rules)
    dealer_total, _ = hand_total(dealer_final)
    dealer_busted = dealer_total > 21

    net = 0.0
    for h in hands:
        bet = bet_units * h["bet_mult"]
        if h["busted"]:
            net -= bet
            continue
        player_total, _ = hand_total(h["cards"])
        if dealer_busted or player_total > dealer_total:
            net += bet
        elif player_total < dealer_total:
            net -= bet
    return true_count, net


def simulate(rules: Rules, n_hands: int, seed: int = 42, bet_units: float = 1.0) -> pd.DataFrame:
    """Flat-bet Monte Carlo simulation. Returns one row per hand with the
    true count at bet time, the shoe it belonged to, and the net result.
    Flat betting decouples the edge/variance-by-count measurement from any
    particular bet ramp -- the ramp is derived afterwards in kelly.py.
    """
    rng = np.random.default_rng(seed)
    shoe = Shoe(rules, rng)

    shoe_ids = np.empty(n_hands, dtype=np.int32)
    true_counts = np.empty(n_hands, dtype=np.float32)
    results = np.empty(n_hands, dtype=np.float32)

    shoe_id = 0
    for i in range(n_hands):
        if shoe.needs_shuffle:
            shoe.shuffle()
            shoe_id += 1
        tc, net = play_round(shoe, rules, bet_units)
        shoe_ids[i] = shoe_id
        true_counts[i] = tc
        results[i] = net

    return pd.DataFrame(
        {
            "shoe_id": shoe_ids,
            "true_count": true_counts,
            "bet_units": bet_units,
            "result_units": results,
        }
    )
