"""apbot: a pokerbot for MIT Pokerbots 2024 Auction Hold'em.

Layering (enforced by tests/test_architecture.py), lowest first:

    core  ->  eval  ->  strategy / opponents  ->  engine  ->  tournament

* ``core``       card encoding, config, actions, the per-seat ``RoundView``, the bot interface.
* ``eval``       hand evaluation and equity. Pure functions of cards.
* ``strategy``   auction bidding and betting. Sees only ``RoundView`` objects.
* ``opponents``  baseline bots and the online opponent model.
* ``engine``     in-process port of the 2024 rules (the only code that knows both hands), the
                 local match runner, and the adapter to the official MIT engine.
* ``tournament`` round robin with duplicate deals, bb/100 with CIs.

Code still to be written raises ``apbot.TODO``. See docs/system-design.md §11 for the list.
"""

from apbot._todo import TODO

__all__ = ["TODO"]
