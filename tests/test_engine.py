import numpy as np
import pytest

from bjsim.engine import play_round
from bjsim.rules import Rules
from bjsim.shoe import Shoe


def test_split_aces_receive_one_card_each():
    rules = Rules()
    shoe = Shoe(rules, np.random.default_rng(0))
    # Dealer 19, split aces make 21 and 20. The 5 and 4 belong to the next round.
    shoe.cards[:8] = [10, 11, 11, 9, 10, 9, 5, 4]

    assert play_round(shoe, rules, bet_units=1.0) == (0.0, 2.0)
    assert shoe.pointer == 6
    assert shoe.running_count == -4


@pytest.mark.parametrize(
    "rules, cards, expected_net, draws",
    [
        (Rules(), [11, 10, 10, 9], 0.0, 6),  # A,A must stand at 12
        (Rules(resplit_aces=True), [11, 10, 10, 9], 3.0, 8),
        (Rules(resplit_aces=True, max_splits=1), [11, 10, 10, 9], 0.0, 6),
        (Rules(resplit_aces=True, max_splits=2), [11, 11, 10, 9], 1.0, 8),
    ],
)
def test_resplitting_aces_obeys_table_rules_and_shared_limit(rules, cards, expected_net, draws):
    shoe = Shoe(rules, np.random.default_rng(0))
    shoe.cards[:8] = [10, 11, 11, 9, *cards]

    assert play_round(shoe, rules, bet_units=1.0) == (0.0, expected_net)
    assert shoe.pointer == draws


def test_split_eights_still_allow_doubling_and_hitting():
    rules = Rules()
    shoe = Shoe(rules, np.random.default_rng(0))
    # 8+3 doubles to 21, 8+2 hits to 20, both beat the dealer's 19.
    shoe.cards[:8] = [10, 8, 8, 9, 3, 2, 10, 10]

    assert play_round(shoe, rules, bet_units=1.0) == (0.0, 3.0)
    assert shoe.pointer == 8
