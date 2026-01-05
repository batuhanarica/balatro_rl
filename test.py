"""
Balatro RL - Unified Test Suite

Hierarchical test structure covering all components:
    1. Card Tests (deck_manager.py)
    2. Joker Tests (jokers.py)
    3. Shop Manager Tests (shop_manager.py)
    4. Scoring Engine Tests (scoring_engine.py)
    5. Consumable Handler Tests (consumable_handler.py)
    6. Environment Integration Tests (balatro_env.py)

Usage:
    python test.py           Run standard tests
    python test.py --all     Run all tests including stress tests
    python test.py --gym     Run Gym compliance tests only
    python test.py --mask    Run action mask tests only
    python test.py --timeout Run timeout tests only
"""

import sys
from collections import Counter

# --- GLOBAL TEST TRACKING ---
failed_tests = {}
passed_count = 0
failed_count = 0


def assert_val(component: str, test_name: str, actual, expected, tolerance=0.001):
    """
    Check a test value and record the result.
    
    Args:
        component: Name of the component being tested.
        test_name: Description of the specific test.
        actual: Actual value returned.
        expected: Expected value.
        tolerance: Tolerance for floating point comparisons.
    
    Returns:
        bool: True if test passed, False otherwise.
    """
    global passed_count, failed_count
    
    # Handle floating point comparison
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        passed = abs(actual - expected) <= tolerance
    else:
        passed = actual == expected
    
    if not passed:
        error_msg = f"{test_name}: Expected {expected}, Got {actual}"
        print(f"  [FAIL] {test_name}")
        if component not in failed_tests:
            failed_tests[component] = []
        failed_tests[component].append(error_msg)
        failed_count += 1
        return False
    
    passed_count += 1
    return True


def print_section(title: str):
    """
    Print a formatted section header.
    
    Args:
        title: The section title to display.
    """
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


# Section 1: Card Tests
def test_cards():
    print_section("SECTION 1: CARD TESTS")
    
    from deck_manager import DeckManager, Card
    
    # 1.1 Test Standard Deck
    print("\n1.1 Standard Deck (Red Deck):")
    dm = DeckManager("Red Deck")
    dm.shuffle()
    dm.draw_cards(8)
    assert_val("Card", "Red Deck Hand Size", len(dm.hand), 8)
    assert_val("Card", "Hand Tensor Shape", dm.get_hand_tensor(20).shape, (20, 9))
    print(f"  Hand: {dm.hand}")
    
    # 1.2 Test Abandoned Deck (No Face Cards)
    print("\n1.2 Abandoned Deck (No Face Cards):")
    dm2 = DeckManager("Abandoned Deck")
    dm2.shuffle()
    dm2.draw_cards(8)
    face_cards = [c for c in dm2.full_deck if c.rank in [11, 12, 13]]
    assert_val("Card", "Abandoned No Face Cards", len(face_cards), 0)
    print(f"  Hand: {dm2.hand}")
    
    # 1.3 Test Card Modifications
    print("\n1.3 Card Modification Tests:")
    card = Card(10, 0)  # 10 of Spades
    print(f"  Base Card: {card}")
    
    # Enhancement (Mult Card)
    card.enhancement = 2  # Mult
    assert_val("Card", "Mult Enhancement Mult", card.get_total_mult(), 4)
    print(f"  After Mult Enhancement: Mult={card.get_total_mult()}")
    
    # Edition (Holographic)
    card.edition = 2  # Holo
    assert_val("Card", "Holo Edition Mult", card.get_total_mult(), 14)  # 4 + 10 from Holo
    print(f"  After Holo Edition: Mult={card.get_total_mult()}")
    
    # Seal (Red)
    card.seal = 1  # Red
    seal_effect = card.get_seal_effect()
    assert_val("Card", "Red Seal Retrigger", seal_effect.get("retrigger", 0), 1)
    print(f"  After Red Seal: Effect={seal_effect}")
    
    # 1.4 Test Special Card Types
    print("\n1.4 Special Card Types:")
    
    # Glass Card (x2 Mult)
    glass = Card(14, 1, enhancement=4)
    assert_val("Card", "Glass xMult", glass.get_total_x_mult(), 2.0)
    print(f"  Glass Card xMult: {glass.get_total_x_mult()}")
    
    # Steel Card (x1.5 when held)
    steel = Card(12, 2, enhancement=5)
    assert_val("Card", "Steel Mult", steel.get_steel_mult(), 1.5)
    print(f"  Steel Card Mult (held): {steel.get_steel_mult()}")
    
    # Gold Card ($3 at round end)
    gold = Card(13, 3, enhancement=7)
    assert_val("Card", "Gold Money", gold.get_gold_money(), 3)
    print(f"  Gold Card Money: ${gold.get_gold_money()}")
    
    # Stone Card (50 chips, no rank/suit)
    stone = Card(5, 0, enhancement=6)
    assert_val("Card", "Stone Base Chips", stone.get_base_chips(), 50)
    assert_val("Card", "Stone Is Stone", stone.is_stone(), True)
    assert_val("Card", "Stone Matches No Suit", stone.matches_suit(0), False)
    print(f"  Stone Card Chips: {stone.get_base_chips()}, Is Stone: {stone.is_stone()}")
    
    # Wild Card (matches all suits)
    wild = Card(7, 1, enhancement=3)
    assert_val("Card", "Wild Is Wild", wild.is_wild(), True)
    assert_val("Card", "Wild Matches Spade", wild.matches_suit(0), True)
    assert_val("Card", "Wild Matches Diamond", wild.matches_suit(3), True)
    print(f"  Wild Card Matches All Suits: {wild.is_wild()}")
    
    # 1.5 Test Rank Modification
    print("\n1.5 Rank Modification:")
    card = Card(13, 0)  # King
    print(f"  Original: {card} (rank={card.rank})")
    card.rank = 14  # King -> Ace
    assert_val("Card", "King to Ace", card.rank, 14)
    print(f"  After +1: {card} (rank={card.rank})")
    
    # 1.6 Test Card Copy
    print("\n1.6 Card Copy:")
    original = Card(14, 0, enhancement=2, edition=1, seal=3)
    copy = original.copy()
    assert_val("Card", "Copy Rank", copy.rank, original.rank)
    assert_val("Card", "Copy Enhancement", copy.enhancement, original.enhancement)
    copy.suit = 1
    assert_val("Card", "Copy Independence", original.suit != copy.suit, True)
    print(f"  Original: {original}, Copy: {copy}")
    
    print("\n  Card Tests Complete!")


# Section 2: Joker Tests
def test_jokers():
    print_section("SECTION 2: JOKER TESTS")
    
    from jokers import Joker, EffectType
    from deck_manager import Card
    from balatro_env import BalatroEnv
    
    env = BalatroEnv(deck_type="Red Deck")
    
    # 2.1 Simple Stat Boosts (Passive)
    print("\n2.1 Passive Jokers:")
    
    # Joker (+4 Mult)
    j = Joker("Joker")
    ctx = {"hand_type": type('obj', (object,), {'name': 'HIGH_CARD'}), "scoring_cards": [], "played_cards": []}
    c, m, x = j.trigger(ctx)
    assert_val("Joker", "Joker +4 Mult", m, 4)
    print(f"  Joker: +{m} Mult")
    
    # Gros Michel (+15 Mult)
    j = Joker("Gros Michel")
    c, m, x = j.trigger({})
    assert_val("Joker", "Gros Michel +15 Mult", m, 15)
    print(f"  Gros Michel: +{m} Mult")
    
    # Cavendish (x3 Mult)
    j = Joker("Cavendish")
    c, m, x = j.trigger({})
    assert_val("Joker", "Cavendish x3 Mult", x, 3.0)
    print(f"  Cavendish: x{x} Mult")
    
    # 2.2 Suit-Based Jokers
    print("\n2.2 Suit-Based Jokers:")
    
    # Greedy Joker (+4 Mult on Diamond)
    j = Joker("Greedy Joker")
    ctx_hit = {"scoring_cards": [Card(10, 3, 0)], "played_cards": []}  # Diamond
    c, m, x = j.trigger(ctx_hit)
    assert_val("Joker", "Greedy Diamond Hit", m, 4)
    ctx_miss = {"scoring_cards": [Card(10, 0, 0)], "played_cards": []}  # Spade
    c, m, x = j.trigger(ctx_miss)
    assert_val("Joker", "Greedy Spade Miss", m, 0)
    print(f"  Greedy Joker: Diamond=+4, Spade=+0")
    
    # Lusty Joker (+4 Mult on Heart)
    j = Joker("Lusty Joker")
    ctx_hit = {"scoring_cards": [Card(10, 1, 0)], "played_cards": []}  # Heart
    c, m, x = j.trigger(ctx_hit)
    assert_val("Joker", "Lusty Heart Hit", m, 4)
    print(f"  Lusty Joker: Heart=+4")
    
    # 2.3 Hand-Based Jokers
    print("\n2.3 Hand-Based Jokers:")
    
    # Sly Joker (+50 Chips on Pair)
    j = Joker("Sly Joker")
    ctx_hit = {"hand_type": type('obj', (object,), {'name': 'PAIR'}), "scoring_cards": []}
    c, m, x = j.trigger(ctx_hit)
    assert_val("Joker", "Sly Pair Hit Chips", c, 50)
    ctx_miss = {"hand_type": type('obj', (object,), {'name': 'HIGH_CARD'}), "scoring_cards": []}
    c, m, x = j.trigger(ctx_miss)
    assert_val("Joker", "Sly High Card Miss", c, 0)
    print(f"  Sly Joker: Pair=+50 Chips, HighCard=+0")
    
    # 2.4 Scaling Jokers
    print("\n2.4 Scaling Jokers:")
    
    # Banner (+40 Chips per discard left)
    j = Joker("Banner")
    ctx = {"game_state": {"discards_left": 3}}
    c, m, x = j.trigger(ctx)
    assert_val("Joker", "Banner 3 Discards", c, 120)
    print(f"  Banner: 3 discards = +{c} Chips")
    
    # Ride the Bus (+1 Mult per hand without face cards)
    j = Joker("Ride the Bus")
    ctx_scale = {"scoring_cards": [Card(2, 0, 0), Card(3, 0, 0)], "hand_type": type('obj', (object,), {'name': 'PAIR'})}
    c, m, x = j.trigger(ctx_scale)
    assert_val("Joker", "Ride the Bus Scale", m, 2)  # Base + 1 scale
    ctx_reset = {"scoring_cards": [Card(13, 0, 0)], "hand_type": type('obj', (object,), {'name': 'HIGH_CARD'})}
    c, m, x = j.trigger(ctx_reset)
    assert_val("Joker", "Ride the Bus Reset", m, 0)
    print(f"  Ride the Bus: Scales on low cards, resets on face")
    
    # Runner (+10 Chips if Straight)
    j = Joker("Runner")
    ctx_scale = {"hand_type": type('obj', (object,), {'name': 'STRAIGHT'})}
    c, m, x = j.trigger(ctx_scale)
    assert_val("Joker", "Runner Straight Scale", c, 20)  # Base 10 + 10 scale
    print(f"  Runner: Straight = +{c} Chips")
    
    # Constellation (x0.1 per Planet)
    j = Joker("Constellation")
    j.counter = 2.0  # Simulate 20 planets
    vec = j.to_vector()
    assert_val("Joker", "Constellation Vector xMult", vec[4], 3.0)
    c, m, x = j.trigger({})
    assert_val("Joker", "Constellation Trigger xMult", x, 3.0)
    print(f"  Constellation: 20 planets = x{x} Mult")
    
    # 2.5 Conditional Modifiers
    print("\n2.5 Conditional Modifiers:")
    
    # Half Joker (+20 Mult if <= 3 cards)
    j = Joker("Half Joker")
    ctx_hit = {"played_cards": [1, 2, 3], "scoring_cards": []}
    c, m, x = j.trigger(ctx_hit)
    assert_val("Joker", "Half Joker 3 Cards", m, 20)
    ctx_miss = {"played_cards": [1, 2, 3, 4], "scoring_cards": []}
    c, m, x = j.trigger(ctx_miss)
    assert_val("Joker", "Half Joker 4 Cards", m, 0)
    print(f"  Half Joker: <=3 cards = +20 Mult")
    
    # Card Sharp (x3 Mult placeholder)
    j = Joker("Card Sharp")
    c, m, x = j.trigger({})
    assert_val("Joker", "Card Sharp xMult", x, 3.0)
    print(f"  Card Sharp: x{x} Mult")
    
    # 2.6 Copy Jokers
    print("\n2.6 Copy Jokers:")
    
    # Blueprint (Copy Right)
    bp = Joker("Blueprint")
    target = Joker("Joker")
    jokers_list = [bp, target]
    ctx = {"jokers": jokers_list, "hand_type": type('obj', (object,), {'name': 'HIGH_CARD'}), "scoring_cards": []}
    c, m, x = bp.trigger(ctx, index=0)
    assert_val("Joker", "Blueprint Copy Right", m, 4)
    print(f"  Blueprint: Copies Joker = +{m} Mult")
    
    # Brainstorm (Copy Leftmost)
    bs = Joker("Brainstorm")
    target = Joker("Greedy Joker")
    jokers_list = [target, bs]
    diamond_card = Card(10, 3, 0)
    ctx = {"jokers": jokers_list, "scoring_cards": [diamond_card], "played_cards": []}
    c, m, x = bs.trigger(ctx, index=1)
    assert_val("Joker", "Brainstorm Copy Leftmost", m, 4)
    print(f"  Brainstorm: Copies Greedy = +{m} Mult")
    
    # 2.7 Rule Benders (Scoring Engine Integration)
    print("\n2.7 Rule Benders:")
    
    # Four Fingers (4 Card Flush)
    cards = [Card(2, 1, 0), Card(5, 1, 0), Card(7, 1, 0), Card(9, 1, 0)]  # 4 Hearts
    modifiers = {"flush_needed": 4, "straight_needed": 4, "straight_gap": 1}
    hand_type, _ = env.scoring_engine.identify_hand(cards, modifiers)
    assert_val("Joker", "Four Fingers Flush", hand_type.name, "FLUSH")
    print(f"  Four Fingers: 4 cards = {hand_type.name}")
    
    # Shortcut (Gap 2 Straight)
    cards = [Card(2, 0, 0), Card(4, 1, 0), Card(6, 2, 0), Card(8, 3, 0), Card(10, 0, 0)]
    modifiers = {"flush_needed": 5, "straight_needed": 5, "straight_gap": 2}
    hand_type, _ = env.scoring_engine.identify_hand(cards, modifiers)
    assert_val("Joker", "Shortcut Straight", hand_type.name, "STRAIGHT")
    print(f"  Shortcut: Gap-2 = {hand_type.name}")
    
    print("\n  Joker Tests Complete!")


# Section 3: Shop Manager Tests
def test_shop():
    print_section("SECTION 3: SHOP MANAGER TESTS")
    
    from shop_manager import ShopManager, calculate_dynamic_limits
    from jokers import Joker
    
    # 3.1 Shop Generation
    print("\n3.1 Shop Generation:")
    shop = ShopManager()
    shop.open_shop()
    
    assert_val("Shop", "Shop Is Open", shop.is_open, True)
    print(f"  Shop Items: {[item.name for item in shop.shop_items]}")
    
    # 3.2 Shop Vector
    print("\n3.2 Shop Vector:")
    vector = shop.get_shop_vector()
    assert_val("Shop", "Vector Shape", vector.shape, (10, 10))
    print(f"  Shop Vector Shape: {vector.shape}")
    
    # 3.3 Dynamic Limits (Base)
    print("\n3.3 Dynamic Limits:")
    base_config = {"jokers": 5, "consumables": 2, "hand_size": 8}
    
    limits = calculate_dynamic_limits(base_config, [], [])
    assert_val("Shop", "Base Joker Slots", limits["joker_slots"], 5)
    assert_val("Shop", "Base Consumable Slots", limits["consumable_slots"], 2)
    assert_val("Shop", "Base Hand Size", limits["hand_size"], 8)
    print(f"  Base Limits: {limits}")
    
    # 3.4 With Troubadour (+2 hand size, -1 consumable)
    print("\n3.4 Modifier Jokers:")
    troub = Joker("Troubadour")
    limits = calculate_dynamic_limits(base_config, [troub], [])
    assert_val("Shop", "Troubadour Hand Size", limits["hand_size"], 10)
    assert_val("Shop", "Troubadour Consumables", limits["consumable_slots"], 1)
    print(f"  With Troubadour: {limits}")
    
    # 3.5 With Negative Edition (+1 joker slot)
    neg_joker = Joker("Joker", edition=4)
    limits = calculate_dynamic_limits(base_config, [neg_joker], [])
    assert_val("Shop", "Negative Joker Slots", limits["joker_slots"], 6)
    print(f"  With Negative Joker: {limits}")
    
    print("\n  Shop Manager Tests Complete!")


# Section 4: Scoring Engine Tests
def test_scoring():
    print_section("SECTION 4: SCORING ENGINE TESTS")
    
    from scoring_engine import ScoringEngine, HandType
    from deck_manager import Card
    
    engine = ScoringEngine()
    
    # 4.1 Hand Identification
    print("\n4.1 Hand Identification:")
    
    # High Card
    cards = [Card(14, 0)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "High Card", hand_type, HandType.HIGH_CARD)
    print(f"  High Card: {hand_type.name}")
    
    # Pair
    cards = [Card(10, 0), Card(10, 1)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Pair", hand_type, HandType.PAIR)
    print(f"  Pair: {hand_type.name}")
    
    # Three of a Kind
    cards = [Card(7, 0), Card(7, 1), Card(7, 2)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Three of a Kind", hand_type, HandType.THREE_OF_A_KIND)
    print(f"  Three of a Kind: {hand_type.name}")
    
    # Flush
    cards = [Card(2, 1), Card(5, 1), Card(7, 1), Card(9, 1), Card(11, 1)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Flush", hand_type, HandType.FLUSH)
    print(f"  Flush: {hand_type.name}")
    
    # Straight
    cards = [Card(5, 0), Card(6, 1), Card(7, 2), Card(8, 3), Card(9, 0)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Straight", hand_type, HandType.STRAIGHT)
    print(f"  Straight: {hand_type.name}")
    
    # Full House
    cards = [Card(10, 0), Card(10, 1), Card(10, 2), Card(5, 0), Card(5, 1)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Full House", hand_type, HandType.FULL_HOUSE)
    print(f"  Full House: {hand_type.name}")
    
    # Four of a Kind
    cards = [Card(8, 0), Card(8, 1), Card(8, 2), Card(8, 3)]
    hand_type, scoring = engine.identify_hand(cards)
    assert_val("Scoring", "Four of a Kind", hand_type, HandType.FOUR_OF_A_KIND)
    print(f"  Four of a Kind: {hand_type.name}")
    
    # 4.2 Score Calculation
    print("\n4.2 Score Calculation:")
    
    # Pair Score
    cards = [Card(10, 0), Card(10, 1)]
    score, name = engine.calculate_score(cards)
    # Base: 10 chips * 2 mult = 20, plus card chips
    print(f"  Pair Score: {score} ({name})")
    assert_val("Scoring", "Pair Score > 0", score > 0, True)
    
    # 4.3 Planet Upgrades
    print("\n4.3 Planet Upgrades:")
    engine.apply_planet_card("Flush")
    assert_val("Scoring", "Planet Upgrade Level", engine.planet_upgrades[HandType.FLUSH], 1)
    print(f"  Flush Level: {engine.planet_upgrades[HandType.FLUSH]}")
    
    print("\n  Scoring Engine Tests Complete!")


# Section 5: Consumable Handler Tests
def test_consumables():
    print_section("SECTION 5: CONSUMABLE HANDLER TESTS")
    
    from consumable_handler import ConsumableHandler, ConsumableContext
    from shop_manager import Consumable
    from jokers import Joker
    from deck_manager import Card
    from scoring_engine import ScoringEngine, HandType
    
    # Mock Context Setup
    class MockDeckManager:
        def __init__(self):
            self.hand = [Card(10, 0), Card(11, 1), Card(12, 2)]
            self.full_deck = self.hand[:]
    
    class MockScoringEngine:
        def __init__(self):
            self.hand_level_bonuses = {ht: {"chips": 0, "mult": 0} for ht in HandType}
            self.planet_upgrades = {ht: 0 for ht in HandType}
    
    dm = MockDeckManager()
    se = MockScoringEngine()
    
    context = ConsumableContext(
        deck_manager=dm,
        scoring_engine=se,
        jokers=[Joker("Joker")],
        consumables=[],
        selected_indices=[0, 1],
        money=10,
        effective_limits={"joker_slots": 5, "consumable_slots": 2, "hand_size": 8}
    )
    
    handler = ConsumableHandler()
    
    # 5.1 Enhancement Cards
    print("\n5.1 Enhancement Cards:")
    consumable = Consumable("The Empress")
    result = handler.use_consumable(consumable, context)
    print(f"  The Empress: {result}")
    assert_val("Consumable", "Empress Success", result.success, True)
    
    # 5.2 Planet Cards
    print("\n5.2 Planet Cards:")
    consumable = Consumable("Mercury")
    result = handler.use_consumable(consumable, context)
    print(f"  Mercury: {result}")
    assert_val("Consumable", "Mercury Success", result.success, True)
    assert_val("Consumable", "Mercury Level Up", se.planet_upgrades[HandType.PAIR], 1)
    
    # 5.3 Money Cards
    print("\n5.3 Money Cards:")
    consumable = Consumable("The Hermit")
    result = handler.use_consumable(consumable, context)
    print(f"  The Hermit: {result}")
    assert_val("Consumable", "Hermit Money Change", result.money_change > 0, True)
    
    # 5.4 Selection Validation
    print("\n5.4 Selection Validation:")
    context.selected_indices = [0]  # Only 1 card
    consumable = Consumable("Death")
    result = handler.use_consumable(consumable, context)
    print(f"  Death (wrong selection): {result}")
    assert_val("Consumable", "Death Requires 2 Cards", result.success, False)
    
    print("\n  Consumable Handler Tests Complete!")


# Section 6: Environment Integration Tests
def test_environment():
    print_section("SECTION 6: ENVIRONMENT INTEGRATION TESTS")
    
    from balatro_env import BalatroEnv
    from jokers import Joker
    
    # 6.1 Environment Creation
    print("\n6.1 Environment Creation:")
    env = BalatroEnv(deck_type="Painted Deck")
    obs, _ = env.reset()
    
    print(f"  Observation Shapes:")
    assert_val("Env", "Hand Shape", obs['hand'].shape, (20, 9))
    assert_val("Env", "Jokers Shape", obs['jokers'].shape, (20, 9))
    assert_val("Env", "Consumables Shape", obs['consumables'].shape, (20, 7))
    assert_val("Env", "State Shape", obs['state'].shape, (10,))
    assert_val("Env", "Shop Shape", obs['shop'].shape, (10, 10))
    print(f"    Hand: {obs['hand'].shape}")
    print(f"    Jokers: {obs['jokers'].shape}")
    print(f"    Consumables: {obs['consumables'].shape}")
    print(f"    State: {obs['state'].shape}")
    print(f"    Shop: {obs['shop'].shape}")
    
    # 6.2 Action Space
    print("\n6.2 Action Space:")
    assert_val("Env", "Total Actions", env.action_space.n, 150)
    print(f"  Total Actions: {env.action_space.n}")
    
    # 6.3 State Vector
    print("\n6.3 State Vector:")
    print(f"  Money:            ${obs['state'][0]:.0f}")
    print(f"  Hands Left:       {obs['state'][1]:.0f}")
    print(f"  Discards Left:    {obs['state'][2]:.0f}")
    print(f"  Ante:             {obs['state'][3]:.0f}")
    print(f"  Score Ratio:      {obs['state'][4]:.2f}")
    print(f"  Joker Slots:      {obs['state'][5]:.0f}")
    print(f"  Consumable Slots: {obs['state'][6]:.0f}")
    print(f"  Hand Size:        {obs['state'][7]:.0f}")
    print(f"  Current Blind:    {obs['state'][8]:.0f}")
    print(f"  Shop Open:        {obs['state'][9]:.0f}")
    
    # 6.4 Dynamic Limits (Stateless Recalculation)
    print("\n6.4 Dynamic Limits Test:")
    initial_limits = env.effective_limits.copy()
    print(f"  Initial: {initial_limits}")
    
    # Add Troubadour (+2 hand size, -1 consumable)
    troub = Joker("Troubadour")
    env.jokers.append(troub)
    env.effective_limits = env._recalculate_limits()
    with_troub = env.effective_limits.copy()
    print(f"  With Troubadour: {with_troub}")
    
    assert_val("Env", "Troubadour Hand Size Change", 
               with_troub["hand_size"] - initial_limits["hand_size"], 2)
    assert_val("Env", "Troubadour Consumable Change", 
               with_troub["consumable_slots"] - initial_limits["consumable_slots"], -1)
    
    # Remove Troubadour (Sell)
    env.jokers.remove(troub)
    env.effective_limits = env._recalculate_limits()
    after_sell = env.effective_limits.copy()
    print(f"  After Selling: {after_sell}")
    
    assert_val("Env", "Sell Restores Hand Size", 
               after_sell["hand_size"], initial_limits["hand_size"])
    
    print("\n  Stateless recalculation working correctly")
    
    print("\n  Environment Tests Complete!")


# Section 7: Gym Compliance and Stress Test
def run_gym_compliance_test():
    """
    Test Gym API compliance and run stress test.
    
    Uses SB3's check_env for validation and performs crash testing
    with random actions to verify environment stability.
    """
    print_section("SECTION 7: GYM COMPLIANCE & STRESS TEST")
    
    from balatro_env import BalatroEnv
    
    try:
        from stable_baselines3.common.env_checker import check_env
        SB3_AVAILABLE = True
    except ImportError:
        SB3_AVAILABLE = False
        print("\n  Stable-Baselines3 not installed. Skipping check_env.")
    
    # 7.1 Create test environment
    print("\n7.1 Creating Test Environment...")
    env = BalatroEnv(deck_type="Red Deck")
    obs, _ = env.reset()
    print("  Environment created successfully")
    
    # 7.2 Print Observation Space Details
    print("\n7.2 Observation Space Details:")
    print(f"  Type: {type(env.observation_space).__name__}")
    
    total_dims = 0
    for key, space in env.observation_space.spaces.items():
        shape = space.shape
        dtype = space.dtype
        size = 1
        for dim in shape:
            size *= dim
        total_dims += size
        
        print(f"\n  {key}:")
        print(f"     Shape: {shape}")
        print(f"     Dtype: {dtype}")
        print(f"     Low:   {space.low.min():.2f}")
        print(f"     High:  {space.high.max():.2f}")
        print(f"     Size:  {size} elements")
    
    print(f"\n  Total Observation Dimensions: {total_dims}")
    
    # 7.3 Action Space Details
    print("\n7.3 Action Space Details:")
    print(f"  Type: {type(env.action_space).__name__}")
    print(f"  Number of Actions: {env.action_space.n}")
    print(f"  Action Range: 0 - {env.action_space.n - 1}")
    
    # 7.4 SB3 check_env (Gym API Compliance)
    if SB3_AVAILABLE:
        print("\n7.4 Stable-Baselines3 Environment Check:")
        try:
            # check_env will raise warnings/errors if non-compliant
            check_env(env, warn=True, skip_render_check=True)
            print("  Environment passed SB3 check_env validation")
            assert_val("GymCompliance", "SB3 check_env", True, True)
        except Exception as e:
            print(f"  check_env failed: {e}")
            assert_val("GymCompliance", "SB3 check_env", False, True)
    else:
        print("\n7.4 SB3 check_env: SKIPPED (not installed)")
    
    # 7.5 Stress Test (1000 Random Actions)
    print("\n7.5 Stress Test (1000 Random Actions):")
    env.reset()
    
    crashes = 0
    errors = []
    max_steps = 1000
    
    for step in range(max_steps):
        try:
            action = env.action_space.sample()  # Random action
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Validate observation structure
            if not isinstance(obs, dict):
                errors.append(f"Step {step}: obs is not a dict")
            
            # Validate reward
            if not isinstance(reward, (int, float)):
                errors.append(f"Step {step}: reward is not numeric")
            
            # Reset if episode ended
            if terminated or truncated:
                obs, _ = env.reset()
                
        except Exception as e:
            crashes += 1
            errors.append(f"Step {step}: CRASH - {str(e)}")
            # Try to recover
            try:
                obs, _ = env.reset()
            except:
                print(f"  Fatal crash at step {step}, cannot recover")
                break
    
    # Report results
    if crashes == 0 and len(errors) == 0:
        print(f"  Completed {max_steps} random steps without crashes")
        assert_val("StressTest", "No Crashes", True, True)
    else:
        print(f"  Crashes: {crashes}")
        print(f"  Errors: {len(errors)}")
        for err in errors[:5]:  # Show first 5 errors
            print(f"    -> {err}")
        if len(errors) > 5:
            print(f"    ... and {len(errors) - 5} more")
        assert_val("StressTest", "No Crashes", False, True)
    
    # 7.6 Observation Value Validation
    print("\n7.6 Observation Value Validation:")
    obs, _ = env.reset()
    
    all_valid = True
    for key, value in obs.items():
        has_nan = np.isnan(value).any()
        has_inf = np.isinf(value).any()
        
        if has_nan or has_inf:
            print(f"  {key}: Contains NaN={has_nan}, Inf={has_inf}")
            all_valid = False
        else:
            print(f"  {key}: No NaN/Inf values")
    
    assert_val("ObsValidation", "No NaN/Inf", all_valid, True)
    
    env.close()
    print("\n  Gym Compliance Tests Complete!")


# Main test runner
def run_all_tests():
    """
    Execute all standard test sections.
    
    Returns:
        bool: True if all tests passed, False otherwise.
    """
    print("\n" + "=" * 60)
    print(" BALATRO RL - COMPREHENSIVE TEST SUITE")
    print("=" * 60)
    
    # Run all test sections
    test_cards()
    test_jokers()
    test_shop()
    test_scoring()
    test_consumables()
    test_environment()
    
    # Final Report
    print_section("TEST RESULTS")
    
    total = passed_count + failed_count
    print(f"\n  Total Tests:  {total}")
    print(f"  Passed:       {passed_count}")
    print(f"  Failed:       {failed_count}")
    
    if failed_tests:
        print("\n  FAILURES:")
        for component, errors in failed_tests.items():
            print(f"\n  [{component}]")
            for err in errors:
                print(f"    -> {err}")
    else:
        print("\n  ALL TESTS PASSED")
    
    print("\n" + "=" * 60)
    
    return failed_count == 0


# Section 7b: Timeout and Logging Tests
def test_timeout_mechanism():
    """
    Test the timeout mechanism prevents infinite loops.
    
    Verifies max_steps attribute exists, step counter increments correctly,
    reset clears the counter, and truncation occurs at the limit.
    """
    print_section("SECTION 7: TIMEOUT AND LOGGING TESTS")
    
    from balatro_env import BalatroEnv
    
    # 7.1 Test max_steps attribute
    print("\n7.1 Testing max_steps attribute:")
    env = BalatroEnv(deck_type="Red Deck")
    assert_val("Timeout", "max_steps exists", hasattr(env, 'max_steps'), True)
    assert_val("Timeout", "max_steps = 1000", env.max_steps, 1000)
    print(f"  max_steps = {env.max_steps}")
    
    # 7.2 Test current_step counter
    print("\n7.2 Testing step counter:")
    obs, _ = env.reset()
    assert_val("Timeout", "current_step after reset", env.current_step, 0)
    
    # Take some steps
    for i in range(10):
        obs, _, _, _, _ = env.step(0)  # Select card 0
    
    assert_val("Timeout", "current_step after 10 steps", env.current_step, 10)
    print(f"  Step counter increments correctly: {env.current_step}")
    
    # 7.3 Test reset clears step counter
    print("\n7.3 Testing reset clears step counter:")
    env.reset()
    assert_val("Timeout", "current_step after second reset", env.current_step, 0)
    print("  Reset clears step counter")
    
    # 7.4 Test truncation at max_steps
    print("\n7.4 Testing truncation at max_steps:")
    env.max_steps = 20  # Lower limit for testing
    env.reset()
    
    truncated = False
    for i in range(25):
        obs, reward, terminated, truncated, info = env.step(0)
        if truncated:
            break
    
    assert_val("Timeout", "Truncation occurs", truncated, True)
    assert_val("Timeout", "Step count at truncation", env.current_step, 20)
    print(f"  Episode truncated at step {env.current_step}")
    
    # 7.5 Test info dict on termination
    print("\n7.5 Testing info dict on termination:")
    assert_val("Timeout", "info has 'ante'", 'ante' in info, True)
    assert_val("Timeout", "info has 'timeout'", 'timeout' in info, True)
    assert_val("Timeout", "timeout flag is True", info.get('timeout', False), True)
    print(f"  Info dict: ante={info.get('ante')}, timeout={info.get('timeout')}")
    
    # Restore max_steps
    env.max_steps = 1000
    env.close()
    
    print("\n  Timeout Tests Complete!")


def test_episode_completion():
    """
    Test that episodes complete properly with timeout.
    
    Runs several episodes with random actions to verify proper
    termination and info dict population.
    """
    print_section("SECTION 8: EPISODE COMPLETION TEST")
    
    from balatro_env import BalatroEnv
    import time
    
    print("\n8.1 Running 3 episodes with random actions...")
    
    env = BalatroEnv(deck_type="Red Deck")
    env.max_steps = 500  # Lower for faster test
    
    episode_stats = []
    
    for ep in range(3):
        obs, _ = env.reset()
        done = False
        steps = 0
        total_reward = 0
        
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        # Should always get info on termination
        assert_val("Episode", f"Ep{ep+1} has info", 'ante' in info, True)
        
        episode_stats.append({
            'steps': steps,
            'reward': total_reward,
            'ante': info.get('ante', 0),
            'timeout': info.get('timeout', False)
        })
        
        print(f"  Episode {ep+1}: Steps={steps}, Reward={total_reward:.1f}, "
              f"Ante={info.get('ante', 0)}, Timeout={info.get('timeout', False)}")
    
    # All episodes should complete
    assert_val("Episode", "All 3 episodes completed", len(episode_stats), 3)
    
    # All should be within max_steps
    for i, stat in enumerate(episode_stats):
        assert_val("Episode", f"Ep{i+1} within max_steps", stat['steps'] <= 500, True)
    
    env.max_steps = 1000  # Restore
    env.close()
    
    print("\n  Episode Completion Tests Complete!")


def test_detailed_logger_callback():
    """
    Test that DetailedLoggerCallback can be imported and initialized.
    
    Verifies the callback creates a CSV file with proper headers.
    """
    print_section("SECTION 9: CALLBACK TESTS")
    
    import os
    import tempfile
    
    print("\n9.1 Testing DetailedLoggerCallback import:")
    try:
        from train import DetailedLoggerCallback
        print("  DetailedLoggerCallback imported successfully")
    except ImportError as e:
        print(f"  Import failed: {e}")
        assert_val("Callback", "Import DetailedLoggerCallback", False, True)
        return
    
    # 9.2 Test instantiation
    print("\n9.2 Testing callback instantiation:")
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = os.path.join(tmpdir, "test_log.csv")
        callback = DetailedLoggerCallback(log_path=log_path)
        
        assert_val("Callback", "CSV file created", os.path.exists(log_path), True)
        
        # Check headers
        with open(log_path, 'r') as f:
            header = f.readline().strip()
        
        assert_val("Callback", "Header has 'ante'", 'ante' in header, True)
        assert_val("Callback", "Header has 'reward'", 'reward' in header, True)
        assert_val("Callback", "Header has 'length'", 'length' in header, True)
        print(f"  CSV created with headers: {header}")
    
    print("\n  Callback Tests Complete!")


def test_plot_function():
    """
    Test that plot_results function handles edge cases gracefully.
    
    Verifies the function doesn't crash on missing files.
    """
    print_section("SECTION 10: PLOTTING TESTS")
    
    print("\n10.1 Testing plot_results import:")
    try:
        from train import plot_results
        print("  plot_results imported successfully")
    except ImportError as e:
        print(f"  Import failed: {e}")
        assert_val("Plot", "Import plot_results", False, True)
        return
    
    # 10.2 Test with non-existent file
    print("\n10.2 Testing with non-existent file:")
    plot_results(log_path="nonexistent_file_12345.csv", save_path="/tmp/test.png")
    print("  Handles missing file gracefully")
    
    print("\n  Plotting Tests Complete!"))


def run_timeout_tests():
    """Run all timeout and logging related tests."""
    test_timeout_mechanism()
    test_episode_completion()
    test_detailed_logger_callback()
    test_plot_function()


# Section 11: Action Mask Tests
def test_action_mask():
    """
    Test action masking functionality.
    
    Verifies action masks are properly included in observations and
    correctly enable/disable actions based on game state.
    """
    print_section("SECTION 11: ACTION MASK TESTS")
    
    from balatro_env import BalatroEnv
    import numpy as np
    
    env = BalatroEnv(deck_type="Red Deck")
    
    # 11.1 Test action_mask in observation space
    print("\n11.1 Testing action_mask in observation space:")
    assert_val("ActionMask", "action_mask in obs space", 
               'action_mask' in env.observation_space.spaces, True)
    print("  action_mask exists in observation space")
    
    # 11.2 Test action_mask shape
    print("\n11.2 Testing action_mask shape:")
    obs, _ = env.reset()
    mask = obs['action_mask']
    assert_val("ActionMask", "mask shape", mask.shape, (150,))
    assert_val("ActionMask", "mask dtype is int8", mask.dtype, np.int8)
    print(f"  action_mask shape: {mask.shape}, dtype: {mask.dtype}")
    
    # 11.3 Test valid actions in gameplay phase
    print("\n11.3 Testing valid actions in gameplay phase:")
    obs, _ = env.reset()
    mask = obs['action_mask']
    
    hand_size = len(env.deck_manager.hand)
    
    # Card selection should be enabled for cards in hand
    card_select_valid = all(mask[i] == 1 for i in range(hand_size))
    assert_val("ActionMask", "Card selection enabled", card_select_valid, True)
    print(f"  Card selection enabled for {hand_size} cards")
    
    # Play/Discard should be disabled (no cards selected)
    assert_val("ActionMask", "Play disabled (no selection)", mask[20], 0)
    assert_val("ActionMask", "Discard disabled (no selection)", mask[21], 0)
    print("  Play/Discard disabled when no cards selected")
    
    # 11.4 Test mask updates after selection
    print("\n11.4 Testing mask updates after card selection:")
    # Select a card
    obs, _, _, _, _ = env.step(0)  # Select card 0
    mask = obs['action_mask']
    
    # Now play should be enabled
    assert_val("ActionMask", "Play enabled after selection", mask[20], 1)
    print("  Play enabled after card selection")
    
    # 11.5 Test shop actions disabled during gameplay
    print("\n11.5 Testing shop actions disabled during gameplay:")
    assert_val("ActionMask", "Buy disabled during gameplay", mask[82], 0)
    assert_val("ActionMask", "Reroll disabled during gameplay", mask[92], 0)
    print("  Shop actions disabled during gameplay"))
    # 11.6 Test at least one action is always valid
    print("\n11.6 Testing fallback (always some valid action):")
    valid_count = np.sum(mask)
    assert_val("ActionMask", "At least 1 valid action", valid_count >= 1, True)
    print(f"  Valid actions count: {valid_count}")
    
    env.close()
    print("\n  Action Mask Tests Complete!")


# Section 12: Dense Reward Tests
def test_dense_rewards():
    """
    Test dense reward shaping functionality.
    
    Verifies that rewards are properly assigned for different actions
    including step penalties, play rewards, and invalid action penalties.
    """
    print_section("SECTION 12: DENSE REWARD TESTS")
    
    from balatro_env import BalatroEnv
    
    env = BalatroEnv(deck_type="Red Deck")
    
    # 12.1 Test HAND_TYPE_REWARDS exists
    print("\n12.1 Testing HAND_TYPE_REWARDS attribute:")
    assert_val("DenseReward", "HAND_TYPE_REWARDS exists", 
               hasattr(env, 'HAND_TYPE_REWARDS'), True)
    print(f"  HAND_TYPE_REWARDS: {len(env.HAND_TYPE_REWARDS)} hand types")
    
    # 12.2 Test step penalty (selection should have step penalty)
    print("\n12.2 Testing step penalty on selection:")
    obs, _ = env.reset()
    obs, reward, _, _, _ = env.step(0)  # Select card 0
    assert_val("DenseReward", "Step penalty applied", reward < 0, True)
    print(f"  Step penalty on selection: {reward}")
    
    # 12.3 Test reward for playing hand
    print("\n12.3 Testing reward for playing a hand:")
    # Select more cards
    for i in range(1, 5):
        obs, _, _, _, _ = env.step(i)
    
    # Play the hand
    obs, reward, _, _, _ = env.step(20)  # Play action
    
    # Should get positive reward for playing
    assert_val("DenseReward", "Playing gives positive reward", reward > 0, True)
    print(f"  Playing hand reward: {reward:.3f}")
    
    # 12.4 Test penalty for invalid action
    print("\n12.4 Testing penalty for invalid action:")
    # Try to play with no cards selected
    obs, reward, _, _, _ = env.step(20)  # Play with nothing selected
    assert_val("DenseReward", "Invalid play gives penalty", reward < 0, True)
    print(f"  Invalid action penalty: {reward}")
    
    env.close()
    print("\n  Dense Reward Tests Complete!")


# Section 13: Masked Sampling Test
def test_action_mask_with_masked_sampling():
    """
    Test that masked sampling works correctly.
    
    Runs an episode using only valid actions (as determined by the mask)
    to verify the masking system functions properly.
    """
    print_section("SECTION 13: MASKED SAMPLING TEST")
    
    from balatro_env import BalatroEnv
    import numpy as np
    
    env = BalatroEnv(deck_type="Red Deck")
    env.max_steps = 200
    
    print("\n13.1 Running episode with masked random actions...")
    
    obs, _ = env.reset()
    done = False
    steps = 0
    invalid_actions = 0
    valid_actions = 0
    plays = 0
    
    while not done and steps < 200:
        mask = obs['action_mask']
        
        # Sample only from valid actions
        valid_indices = np.where(mask == 1)[0]
        if len(valid_indices) > 0:
            action = np.random.choice(valid_indices)
            valid_actions += 1
            if action == 20:
                plays += 1
        else:
            action = 0  # Fallback
            invalid_actions += 1
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
    
    print(f"  Steps: {steps}")
    print(f"  Valid actions: {valid_actions}")
    print(f"  Plays made: {plays}")
    print(f"  Invalid fallbacks: {invalid_actions}")
    
    # With masking, we should have many more plays
    assert_val("MaskedSampling", "Some plays made", plays > 0, True)
    assert_val("MaskedSampling", "Mostly valid actions", valid_actions > invalid_actions, True)
    
    env.close()
    print("\n  Masked Sampling Tests Complete!")


def run_action_mask_tests():
    """Run all action mask and dense reward related tests."""
    test_action_mask()
    test_dense_rewards()
    test_action_mask_with_masked_sampling()


if __name__ == "__main__":
    import argparse
    import numpy as np
    
    parser = argparse.ArgumentParser(description="Balatro RL Test Suite")
    parser.add_argument("--gym", action="store_true", 
                       help="Run Gym compliance and stress tests only")
    parser.add_argument("--timeout", action="store_true",
                       help="Run timeout and logging tests only")
    parser.add_argument("--mask", action="store_true",
                       help="Run action mask and dense reward tests only")
    parser.add_argument("--all", action="store_true",
                       help="Run all tests including Gym compliance")
    args = parser.parse_args()
    
    if args.gym:
        # Run only Gym compliance tests
        run_gym_compliance_test()
        success = failed_count == 0
    elif args.timeout:
        # Run timeout and logging tests
        run_timeout_tests()
        success = failed_count == 0
    elif args.mask:
        # Run action mask tests
        run_action_mask_tests()
        success = failed_count == 0
    elif args.all:
        # Run all tests including Gym compliance and timeout
        success = run_all_tests()
        run_gym_compliance_test()
        run_timeout_tests()
        run_action_mask_tests()
        success = success and (failed_count == 0)
    else:
        # Default: Run standard tests
        success = run_all_tests()
    
    sys.exit(0 if success else 1)
