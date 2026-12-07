from apbot.core.cards import card_str, make_deck, parse_card, parse_cards, rank_of, remaining, suit_of


def test_roundtrip_all_cards():
    for c in range(52):
        assert parse_card(card_str(c)) == c


def test_encoding():
    assert parse_card("2c") == 0 and parse_card("As") == 51
    assert rank_of(parse_card("Td")) == 8 and suit_of(parse_card("Td")) == 1
    assert parse_cards("AsKd Qh") == (51, 45, 42)


def test_short_deck_and_remaining():
    d = make_deck("TJQKA")
    assert len(d) == 20 and len(set(d.tolist())) == 20
    left = remaining(d, parse_cards("AsAh"), [parse_card("Tc")])
    assert len(left) == 17 and parse_card("As") not in left.tolist()
