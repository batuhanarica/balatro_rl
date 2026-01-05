import random
from typing import List, Dict, Tuple, Optional, Any
from enum import IntEnum

from shop_manager import CONSUMABLE_DEFINITIONS, Consumable, ItemType
from jokers import Joker, JOKER_DEFINITIONS


# --- ENHANCEMENT CONSTANTS ---
class Enhancement(IntEnum):
    NONE = 0
    BONUS = 1      # +30 Chips
    MULT = 2       # +4 Mult
    WILD = 3       # Counts as all suits
    GLASS = 4      # x2 Mult, may break
    STEEL = 5      # x1.5 Mult while in hand
    STONE = 6      # +50 Chips, no rank/suit
    GOLD = 7       # $3 when held at end of round
    LUCKY = 8      # 1/5 chance +20 Mult, 1/15 chance +$20


class Edition(IntEnum):
    NONE = 0
    FOIL = 1       # +50 Chips
    HOLO = 2       # +10 Mult
    POLY = 3       # x1.5 Mult
    NEGATIVE = 4   # +1 Joker/Consumable slot


class Seal(IntEnum):
    NONE = 0
    RED = 1        # Retrigger this card
    BLUE = 2       # Creates Planet card when held
    GOLD = 3       # Earn $3 when played
    PURPLE = 4     # Creates Tarot when discarded


# --- RESULT CLASS ---
class UseResult:
    """
    Result of using a consumable.
    Contains success status, message, and any spawned items.
    """
    def __init__(self, success: bool, message: str = ""):
        self.success = success
        self.message = message
        self.spawned_jokers: List[Joker] = []
        self.spawned_consumables: List[Consumable] = []
        self.money_change: int = 0
        self.cards_destroyed: int = 0
        self.cards_modified: int = 0

    def __repr__(self):
        status = "OK" if self.success else "FAIL"
        return f"[{status}] {self.message}"


# --- CONTEXT CLASS ---
class ConsumableContext:
    """
    Holds all references needed to execute consumable effects.
    Passed to the handler to avoid circular imports.
    """
    def __init__(self, 
                 deck_manager,          # DeckManager instance
                 scoring_engine,        # ScoringEngine instance  
                 jokers: List[Joker],   # Current joker list
                 consumables: List[Consumable],  # Current consumable list
                 selected_indices: List[int],    # Selected card indices in hand
                 money: int,            # Current money
                 effective_limits: dict # Dynamic slot limits
                 ):
        self.deck_manager = deck_manager
        self.scoring_engine = scoring_engine
        self.jokers = jokers
        self.consumables = consumables
        self.selected_indices = selected_indices
        self.money = money
        self.effective_limits = effective_limits
        
        # Track last used consumable for "The Fool"
        self.last_used_consumable: Optional[str] = None


# --- MAIN HANDLER CLASS ---
class ConsumableHandler:
    """
    Handles execution of all consumable effects.
    Maps string actions from CONSUMABLE_DEFINITIONS to actual game logic.
    """
    
    def __init__(self):
        # Track last used tarot/planet for The Fool
        self.last_used_name: Optional[str] = None
        self.last_used_type: Optional[ItemType] = None
    
    def use_consumable(self, consumable: Consumable, context: ConsumableContext) -> UseResult:
        """
        Main entry point for using a consumable.
        
        Args:
            consumable: The Consumable object to use
            context: ConsumableContext with all game state references
            
        Returns:
            UseResult with success status and effects
        """
        # Get action definition
        definition = CONSUMABLE_DEFINITIONS.get(consumable.name, {})
        action = definition.get("action", "none")
        targets_needed = definition.get("targets", 0)
        
        # --- SELECTION VALIDATION ---
        selected_count = len(context.selected_indices)
        
        # Actions that require EXACT selection
        exact_selection_actions = ["convert_card", "death"]
        if action in exact_selection_actions:
            if selected_count != targets_needed:
                return UseResult(False, f"Need exactly {targets_needed} cards selected (have {selected_count})")
        
        # Actions that require UP TO selection
        up_to_selection_actions = [
            "enhance_lucky", "enhance_mult", "enhance_bonus", "enhance_wild",
            "enhance_steel", "enhance_glass", "enhance_gold", "enhance_stone",
            "rank_up", "destroy_cards", "convert_suit", "add_seal",
            "add_edition_card", "duplicate_card"
        ]
        if action in up_to_selection_actions:
            if selected_count == 0:
                return UseResult(False, f"Need at least 1 card selected")
            if selected_count > targets_needed:
                return UseResult(False, f"Too many cards selected (max {targets_needed})")
        
        # --- ACTION DISPATCH ---
        result = self._dispatch_action(action, consumable, context, definition)
        
        # Track for The Fool (only if successful)
        if result.success and consumable.item_type in [ItemType.TAROT, ItemType.PLANET]:
            self.last_used_name = consumable.name
            self.last_used_type = consumable.item_type
        
        return result
    
    def _dispatch_action(self, action: str, consumable: Consumable, 
                        context: ConsumableContext, definition: dict) -> UseResult:
        """Routes action string to appropriate handler method."""
        
        # === ENHANCEMENT ACTIONS ===
        if action == "enhance_lucky":
            return self._enhance_cards(context, Enhancement.LUCKY, definition.get("targets", 2))
        elif action == "enhance_mult":
            return self._enhance_cards(context, Enhancement.MULT, definition.get("targets", 2))
        elif action == "enhance_bonus":
            return self._enhance_cards(context, Enhancement.BONUS, definition.get("targets", 2))
        elif action == "enhance_wild":
            return self._enhance_cards(context, Enhancement.WILD, definition.get("targets", 1))
        elif action == "enhance_steel":
            return self._enhance_cards(context, Enhancement.STEEL, definition.get("targets", 1))
        elif action == "enhance_glass":
            return self._enhance_cards(context, Enhancement.GLASS, definition.get("targets", 1))
        elif action == "enhance_gold":
            return self._enhance_cards(context, Enhancement.GOLD, definition.get("targets", 1))
        elif action == "enhance_stone":
            return self._enhance_cards(context, Enhancement.STONE, definition.get("targets", 1))
        
        # === SUIT CONVERSION ===
        elif action == "convert_suit":
            target_suit = definition.get("suit", 0)
            return self._convert_suit(context, target_suit, definition.get("targets", 3))
        
        # === CARD MANIPULATION ===
        elif action == "convert_card":  # Death
            return self._convert_card(context)
        elif action == "rank_up":  # Strength
            return self._rank_up(context, definition.get("targets", 2))
        elif action == "destroy_cards":  # Hanged Man
            return self._destroy_cards(context, definition.get("targets", 2))
        elif action == "duplicate_card":  # Cryptid
            return self._duplicate_card(context)
        
        # === MONEY ACTIONS ===
        elif action == "double_money":  # Hermit
            return self._double_money(context, definition.get("max", 20))
        elif action == "sell_value_money":  # Temperance
            return self._sell_value_money(context, definition.get("max", 50))
        
        # === SPAWN ACTIONS ===
        elif action == "spawn_joker":  # Judgement
            return self._spawn_random_joker(context)
        elif action == "spawn_legendary_joker":  # The Soul
            return self._spawn_legendary_joker(context)
        elif action == "spawn_rare_joker_lose_money":  # Wraith
            return self._spawn_rare_joker_lose_money(context)
        elif action == "spawn_tarots":  # Emperor
            return self._spawn_tarots(context, definition.get("targets", 2))
        elif action == "spawn_planets":  # High Priestess
            return self._spawn_planets(context, definition.get("targets", 2))
        
        # === HAND LEVELING ===
        elif action == "level_hand":  # All Planet cards
            hand_name = definition.get("hand", "HIGH_CARD")
            return self._level_hand(context, hand_name)
        elif action == "level_all_hands":  # Black Hole
            return self._level_all_hands(context)
        
        # === EDITION/SEAL ACTIONS ===
        elif action == "edition_joker":  # Wheel of Fortune
            chance = definition.get("chance", 0.25)
            return self._edition_joker(context, chance)
        elif action == "add_seal":
            seal_name = definition.get("seal", "gold")
            return self._add_seal(context, seal_name)
        elif action == "add_edition_card":  # Aura
            return self._add_edition_card(context)
        
        # === SPECIAL SPECTRAL ACTIONS ===
        elif action == "copy_last_tarot":  # The Fool
            return self._copy_last_tarot(context)
        elif action == "convert_all_to_suit":  # Sigil
            return self._convert_all_to_suit(context)
        elif action == "convert_all_to_rank_minus_hand":  # Ouija
            return self._convert_all_to_rank(context)
        elif action == "add_negative_minus_hand":  # Ectoplasm
            return self._add_negative_to_joker(context)
        elif action == "destroy_cards_gain_money":  # Immolate
            return self._destroy_cards_gain_money(context, definition.get("targets", 5), 
                                                   definition.get("money", 20))
        elif action == "copy_joker_destroy_others":  # Ankh
            return self._copy_joker_destroy_others(context)
        elif action == "add_polychrome_destroy_others":  # Hex
            return self._add_polychrome_destroy_others(context)
        elif action == "destroy_random_add_enhanced":  # Familiar
            return self._destroy_add_enhanced(context, "face")
        elif action == "destroy_random_add_aces":  # Grim
            return self._destroy_add_enhanced(context, "aces")
        elif action == "destroy_random_add_numbered":  # Incantation
            return self._destroy_add_enhanced(context, "numbered")
        
        # === UNKNOWN ACTION ===
        return UseResult(False, f"Unknown action: {action}")
    
    # =========================================================================
    # ENHANCEMENT METHODS
    # =========================================================================
    
    def _enhance_cards(self, context: ConsumableContext, 
                       enhancement: Enhancement, max_targets: int) -> UseResult:
        """Enhances selected cards with the given enhancement type."""
        cards_to_enhance = min(len(context.selected_indices), max_targets)
        
        for i in range(cards_to_enhance):
            idx = context.selected_indices[i]
            if 0 <= idx < len(context.deck_manager.hand):
                context.deck_manager.hand[idx].enhancement = enhancement
        
        result = UseResult(True, f"Enhanced {cards_to_enhance} cards to {enhancement.name}")
        result.cards_modified = cards_to_enhance
        return result
    
    # =========================================================================
    # SUIT/RANK CONVERSION METHODS
    # =========================================================================
    
    def _convert_suit(self, context: ConsumableContext, 
                      target_suit: int, max_targets: int) -> UseResult:
        """Converts selected cards to the target suit."""
        suit_names = {0: "Spades", 1: "Hearts", 2: "Clubs", 3: "Diamonds"}
        cards_converted = min(len(context.selected_indices), max_targets)
        
        for i in range(cards_converted):
            idx = context.selected_indices[i]
            if 0 <= idx < len(context.deck_manager.hand):
                context.deck_manager.hand[idx].suit = target_suit
        
        result = UseResult(True, f"Converted {cards_converted} cards to {suit_names.get(target_suit, '?')}")
        result.cards_modified = cards_converted
        return result
    
    def _convert_card(self, context: ConsumableContext) -> UseResult:
        """Death: Converts left selected card into copy of right selected card."""
        if len(context.selected_indices) != 2:
            return UseResult(False, "Death requires exactly 2 cards selected")
        
        left_idx, right_idx = sorted(context.selected_indices)
        hand = context.deck_manager.hand
        
        if left_idx >= len(hand) or right_idx >= len(hand):
            return UseResult(False, "Invalid card indices")
        
        # Copy rank and suit from right to left
        hand[left_idx].rank = hand[right_idx].rank
        hand[left_idx].suit = hand[right_idx].suit
        # Note: Enhancement/Edition/Seal are NOT copied
        
        result = UseResult(True, f"Converted {hand[left_idx]} into copy of {hand[right_idx]}")
        result.cards_modified = 1
        return result
    
    def _rank_up(self, context: ConsumableContext, max_targets: int) -> UseResult:
        """Strength: Increases rank of selected cards by 1 (King wraps to Ace)."""
        cards_modified = min(len(context.selected_indices), max_targets)
        
        for i in range(cards_modified):
            idx = context.selected_indices[i]
            if 0 <= idx < len(context.deck_manager.hand):
                card = context.deck_manager.hand[idx]
                if card.rank == 13:  # King -> Ace
                    card.rank = 14
                elif card.rank == 14:  # Ace -> 2
                    card.rank = 2
                else:
                    card.rank += 1
        
        result = UseResult(True, f"Increased rank of {cards_modified} cards")
        result.cards_modified = cards_modified
        return result
    
    def _convert_all_to_suit(self, context: ConsumableContext) -> UseResult:
        """Sigil: Converts all cards in hand to random suit."""
        target_suit = random.choice([0, 1, 2, 3])
        suit_names = {0: "Spades", 1: "Hearts", 2: "Clubs", 3: "Diamonds"}
        
        count = 0
        for card in context.deck_manager.hand:
            card.suit = target_suit
            count += 1
        
        result = UseResult(True, f"All {count} cards converted to {suit_names[target_suit]}")
        result.cards_modified = count
        return result
    
    def _convert_all_to_rank(self, context: ConsumableContext) -> UseResult:
        """Ouija: Converts all cards to random rank, -1 hand size (handled by env)."""
        target_rank = random.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        rank_names = {11: 'J', 12: 'Q', 13: 'K', 14: 'A'}
        rank_str = rank_names.get(target_rank, str(target_rank))
        
        count = 0
        for card in context.deck_manager.hand:
            card.rank = target_rank
            count += 1
        
        result = UseResult(True, f"All {count} cards converted to {rank_str} (hand size -1)")
        result.cards_modified = count
        # Note: Hand size reduction must be handled by BalatroEnv
        return result
    
    # =========================================================================
    # DESTROY METHODS
    # =========================================================================
    
    def _destroy_cards(self, context: ConsumableContext, max_targets: int) -> UseResult:
        """Hanged Man: Destroys selected cards permanently."""
        to_destroy = min(len(context.selected_indices), max_targets)
        indices = sorted(context.selected_indices[:to_destroy], reverse=True)
        
        destroyed_cards = []
        for idx in indices:
            if 0 <= idx < len(context.deck_manager.hand):
                card = context.deck_manager.hand.pop(idx)
                destroyed_cards.append(str(card))
                # Also remove from full_deck for permanent destruction
                if card in context.deck_manager.full_deck:
                    context.deck_manager.full_deck.remove(card)
        
        result = UseResult(True, f"Destroyed {len(destroyed_cards)} cards: {', '.join(destroyed_cards)}")
        result.cards_destroyed = len(destroyed_cards)
        return result
    
    def _destroy_cards_gain_money(self, context: ConsumableContext, 
                                   num_cards: int, money_gain: int) -> UseResult:
        """Immolate: Destroys random cards and gains money."""
        hand = context.deck_manager.hand
        
        to_destroy = min(num_cards, len(hand))
        if to_destroy == 0:
            return UseResult(False, "No cards to destroy")
        
        # Select random cards
        indices = random.sample(range(len(hand)), to_destroy)
        indices.sort(reverse=True)
        
        for idx in indices:
            card = hand.pop(idx)
            if card in context.deck_manager.full_deck:
                context.deck_manager.full_deck.remove(card)
        
        result = UseResult(True, f"Destroyed {to_destroy} cards, gained ${money_gain}")
        result.cards_destroyed = to_destroy
        result.money_change = money_gain
        return result
    
    def _destroy_add_enhanced(self, context: ConsumableContext, card_type: str) -> UseResult:
        """Familiar/Grim/Incantation: Destroy random card, add enhanced cards."""
        hand = context.deck_manager.hand
        full_deck = context.deck_manager.full_deck
        
        if not hand:
            return UseResult(False, "No cards in hand to destroy")
        
        # Destroy 1 random card
        destroy_idx = random.randint(0, len(hand) - 1)
        destroyed = hand.pop(destroy_idx)
        if destroyed in full_deck:
            full_deck.remove(destroyed)
        
        # Create new cards based on type
        from deck_manager import Card
        new_cards = []
        
        if card_type == "face":  # Familiar
            for _ in range(3):
                rank = random.choice([11, 12, 13])  # J, Q, K
                suit = random.choice([0, 1, 2, 3])
                card = Card(rank, suit, enhancement=random.choice([1, 2, 3, 4]))
                new_cards.append(card)
        elif card_type == "aces":  # Grim
            for _ in range(2):
                suit = random.choice([0, 1, 2, 3])
                card = Card(14, suit, enhancement=random.choice([1, 2, 3, 4]))
                new_cards.append(card)
        elif card_type == "numbered":  # Incantation
            for _ in range(4):
                rank = random.choice([2, 3, 4, 5, 6, 7, 8, 9, 10])
                suit = random.choice([0, 1, 2, 3])
                card = Card(rank, suit, enhancement=random.choice([1, 2, 3, 4]))
                new_cards.append(card)
        
        # Add to deck and hand
        for card in new_cards:
            full_deck.append(card)
            hand.append(card)
        
        result = UseResult(True, f"Destroyed {destroyed}, added {len(new_cards)} enhanced {card_type} cards")
        result.cards_destroyed = 1
        result.cards_modified = len(new_cards)
        return result
    
    # =========================================================================
    # MONEY METHODS
    # =========================================================================
    
    def _double_money(self, context: ConsumableContext, max_gain: int) -> UseResult:
        """Hermit: Doubles money up to max gain."""
        gain = min(context.money, max_gain)
        
        result = UseResult(True, f"Doubled money (+${gain}, max ${max_gain})")
        result.money_change = gain
        return result
    
    def _sell_value_money(self, context: ConsumableContext, max_gain: int) -> UseResult:
        """Temperance: Gain money equal to total sell value of jokers."""
        total_sell = sum(j.sell_value for j in context.jokers)
        gain = min(total_sell, max_gain)
        
        result = UseResult(True, f"Gained ${gain} from joker sell values (max ${max_gain})")
        result.money_change = gain
        return result
    
    # =========================================================================
    # SPAWN METHODS  
    # =========================================================================
    
    def _spawn_random_joker(self, context: ConsumableContext) -> UseResult:
        """Judgement: Spawns a random common/uncommon joker."""
        # Check slot availability
        current_jokers = len(context.jokers)
        max_jokers = context.effective_limits.get("joker_slots", 5)
        
        if current_jokers >= max_jokers:
            return UseResult(False, "No joker slots available")
        
        # Pick from common/uncommon pool
        pool = [name for name, stats in JOKER_DEFINITIONS.items() 
                if stats.get("rarity", 1) <= 2]
        
        if not pool:
            return UseResult(False, "No jokers in pool")
        
        joker_name = random.choice(pool)
        new_joker = Joker(joker_name)
        
        result = UseResult(True, f"Spawned {joker_name}")
        result.spawned_jokers.append(new_joker)
        return result
    
    def _spawn_legendary_joker(self, context: ConsumableContext) -> UseResult:
        """The Soul: Spawns a legendary joker."""
        current_jokers = len(context.jokers)
        max_jokers = context.effective_limits.get("joker_slots", 5)
        
        if current_jokers >= max_jokers:
            return UseResult(False, "No joker slots available")
        
        # Pick from legendary pool (rarity 4)
        pool = [name for name, stats in JOKER_DEFINITIONS.items() 
                if stats.get("rarity", 1) == 4]
        
        if not pool:
            # Fallback to rare if no legendaries defined
            pool = [name for name, stats in JOKER_DEFINITIONS.items() 
                    if stats.get("rarity", 1) == 3]
        
        if not pool:
            return UseResult(False, "No legendary jokers defined")
        
        joker_name = random.choice(pool)
        new_joker = Joker(joker_name)
        
        result = UseResult(True, f"Spawned Legendary: {joker_name}")
        result.spawned_jokers.append(new_joker)
        return result
    
    def _spawn_rare_joker_lose_money(self, context: ConsumableContext) -> UseResult:
        """Wraith: Spawns rare joker, sets money to 0."""
        current_jokers = len(context.jokers)
        max_jokers = context.effective_limits.get("joker_slots", 5)
        
        if current_jokers >= max_jokers:
            return UseResult(False, "No joker slots available")
        
        # Pick from rare pool (rarity 3)
        pool = [name for name, stats in JOKER_DEFINITIONS.items() 
                if stats.get("rarity", 1) == 3]
        
        if not pool:
            pool = [name for name, stats in JOKER_DEFINITIONS.items() 
                    if stats.get("rarity", 1) >= 2]
        
        joker_name = random.choice(pool) if pool else "Joker"
        new_joker = Joker(joker_name)
        
        result = UseResult(True, f"Spawned Rare: {joker_name}, money set to $0")
        result.spawned_jokers.append(new_joker)
        result.money_change = -context.money  # Set to 0
        return result
    
    def _spawn_tarots(self, context: ConsumableContext, count: int) -> UseResult:
        """Emperor: Spawns random tarot cards."""
        current_cons = len(context.consumables)
        max_cons = context.effective_limits.get("consumable_slots", 2)
        available = max_cons - current_cons
        
        if available <= 0:
            return UseResult(False, "No consumable slots available")
        
        to_spawn = min(count, available)
        tarot_pool = [name for name, stats in CONSUMABLE_DEFINITIONS.items() 
                      if stats.get("type") == ItemType.TAROT]
        
        spawned = []
        for _ in range(to_spawn):
            name = random.choice(tarot_pool)
            spawned.append(Consumable(name))
        
        result = UseResult(True, f"Spawned {len(spawned)} Tarot cards")
        result.spawned_consumables = spawned
        return result
    
    def _spawn_planets(self, context: ConsumableContext, count: int) -> UseResult:
        """High Priestess: Spawns random planet cards."""
        current_cons = len(context.consumables)
        max_cons = context.effective_limits.get("consumable_slots", 2)
        available = max_cons - current_cons
        
        if available <= 0:
            return UseResult(False, "No consumable slots available")
        
        to_spawn = min(count, available)
        planet_pool = [name for name, stats in CONSUMABLE_DEFINITIONS.items() 
                       if stats.get("type") == ItemType.PLANET]
        
        spawned = []
        for _ in range(to_spawn):
            name = random.choice(planet_pool)
            spawned.append(Consumable(name))
        
        result = UseResult(True, f"Spawned {len(spawned)} Planet cards")
        result.spawned_consumables = spawned
        return result
    
    # =========================================================================
    # HAND LEVELING METHODS
    # =========================================================================
    
    def _level_hand(self, context: ConsumableContext, hand_name: str) -> UseResult:
        """Planet cards: Level up a specific hand type."""
        from scoring_engine import HandType
        
        try:
            hand_type = HandType[hand_name]
        except KeyError:
            return UseResult(False, f"Unknown hand type: {hand_name}")
        
        # Increase level in scoring engine
        # Each level adds chips and mult based on hand type
        level_bonuses = {
            HandType.HIGH_CARD: (10, 1),
            HandType.PAIR: (15, 1),
            HandType.TWO_PAIR: (20, 1),
            HandType.THREE_OF_A_KIND: (20, 2),
            HandType.STRAIGHT: (30, 3),
            HandType.FLUSH: (15, 2),
            HandType.FULL_HOUSE: (25, 2),
            HandType.FOUR_OF_A_KIND: (30, 3),
            HandType.STRAIGHT_FLUSH: (40, 4),
            HandType.ROYAL_FLUSH: (40, 4),
            HandType.FIVE_OF_A_KIND: (35, 3),
            HandType.FLUSH_HOUSE: (40, 4),
            HandType.FLUSH_FIVE: (50, 5),
        }
        
        chips_add, mult_add = level_bonuses.get(hand_type, (10, 1))
        
        context.scoring_engine.hand_level_bonuses[hand_type]["chips"] += chips_add
        context.scoring_engine.hand_level_bonuses[hand_type]["mult"] += mult_add
        context.scoring_engine.planet_upgrades[hand_type] += 1
        
        level = context.scoring_engine.planet_upgrades[hand_type]
        result = UseResult(True, f"{hand_name} leveled to {level} (+{chips_add} Chips, +{mult_add} Mult)")
        return result
    
    def _level_all_hands(self, context: ConsumableContext) -> UseResult:
        """Black Hole: Level up ALL hand types by 1."""
        from scoring_engine import HandType
        
        count = 0
        for hand_type in HandType:
            # Simple +10 chips, +1 mult per hand
            context.scoring_engine.hand_level_bonuses[hand_type]["chips"] += 10
            context.scoring_engine.hand_level_bonuses[hand_type]["mult"] += 1
            context.scoring_engine.planet_upgrades[hand_type] += 1
            count += 1
        
        result = UseResult(True, f"All {count} hand types leveled up!")
        return result
    
    # =========================================================================
    # EDITION/SEAL METHODS
    # =========================================================================
    
    def _edition_joker(self, context: ConsumableContext, chance: float) -> UseResult:
        """Wheel of Fortune: Chance to add random edition to random joker."""
        if not context.jokers:
            return UseResult(False, "No jokers to modify")
        
        if random.random() > chance:
            return UseResult(True, "Wheel of Fortune: No effect this time")
        
        # Pick random joker without edition
        candidates = [j for j in context.jokers if j.edition == 0]
        if not candidates:
            candidates = context.jokers  # All have editions, pick any
        
        target = random.choice(candidates)
        target.edition = random.choice([1, 2, 3])  # Foil, Holo, or Poly
        
        edition_names = {1: "Foil", 2: "Holographic", 3: "Polychrome"}
        result = UseResult(True, f"Added {edition_names[target.edition]} to {target.name}")
        return result
    
    def _add_seal(self, context: ConsumableContext, seal_name: str) -> UseResult:
        """Add seal to selected card."""
        if not context.selected_indices:
            return UseResult(False, "No card selected")
        
        seal_map = {"red": 1, "blue": 2, "gold": 3, "purple": 4}
        seal_value = seal_map.get(seal_name.lower(), 0)
        
        idx = context.selected_indices[0]
        if 0 <= idx < len(context.deck_manager.hand):
            context.deck_manager.hand[idx].seal = seal_value
            result = UseResult(True, f"Added {seal_name.title()} Seal to card")
            result.cards_modified = 1
            return result
        
        return UseResult(False, "Invalid card index")
    
    def _add_edition_card(self, context: ConsumableContext) -> UseResult:
        """Aura: Add random edition to selected card."""
        if not context.selected_indices:
            return UseResult(False, "No card selected")
        
        idx = context.selected_indices[0]
        if 0 <= idx < len(context.deck_manager.hand):
            edition = random.choice([1, 2, 3])  # Foil, Holo, Poly
            context.deck_manager.hand[idx].edition = edition
            
            edition_names = {1: "Foil", 2: "Holographic", 3: "Polychrome"}
            result = UseResult(True, f"Added {edition_names[edition]} to card")
            result.cards_modified = 1
            return result
        
        return UseResult(False, "Invalid card index")
    
    def _add_negative_to_joker(self, context: ConsumableContext) -> UseResult:
        """Ectoplasm: Add Negative to random joker, -1 hand size."""
        if not context.jokers:
            return UseResult(False, "No jokers to modify")
        
        target = random.choice(context.jokers)
        target.edition = 4  # Negative
        
        result = UseResult(True, f"Added Negative to {target.name} (hand size -1)")
        # Note: Hand size reduction handled by BalatroEnv
        return result
    
    # =========================================================================
    # SPECIAL METHODS
    # =========================================================================
    
    def _copy_last_tarot(self, context: ConsumableContext) -> UseResult:
        """The Fool: Creates copy of last used Tarot/Planet."""
        if self.last_used_name is None:
            return UseResult(False, "No Tarot/Planet used yet this run")
        
        # Check slot availability
        current_cons = len(context.consumables)
        max_cons = context.effective_limits.get("consumable_slots", 2)
        
        if current_cons >= max_cons:
            return UseResult(False, "No consumable slots available")
        
        new_consumable = Consumable(self.last_used_name)
        
        result = UseResult(True, f"Created copy of {self.last_used_name}")
        result.spawned_consumables.append(new_consumable)
        return result
    
    def _duplicate_card(self, context: ConsumableContext) -> UseResult:
        """Cryptid: Creates 2 copies of selected card."""
        if not context.selected_indices:
            return UseResult(False, "No card selected")
        
        idx = context.selected_indices[0]
        hand = context.deck_manager.hand
        full_deck = context.deck_manager.full_deck
        
        if not (0 <= idx < len(hand)):
            return UseResult(False, "Invalid card index")
        
        from deck_manager import Card
        original = hand[idx]
        
        # Create 2 copies
        for _ in range(2):
            copy = Card(original.rank, original.suit, 
                       original.enhancement, original.edition, original.seal)
            hand.append(copy)
            full_deck.append(copy)
        
        result = UseResult(True, f"Created 2 copies of {original}")
        result.cards_modified = 2
        return result
    
    def _copy_joker_destroy_others(self, context: ConsumableContext) -> UseResult:
        """Ankh: Copy random joker, destroy all others."""
        if not context.jokers:
            return UseResult(False, "No jokers to copy")
        
        # Pick random joker to copy
        original = random.choice(context.jokers)
        copy = Joker(original.name, original.edition)
        copy.counter = original.counter
        
        # Clear all jokers
        destroyed_count = len(context.jokers)
        context.jokers.clear()
        
        result = UseResult(True, f"Copied {original.name}, destroyed {destroyed_count - 1} other jokers")
        result.spawned_jokers.append(copy)
        return result
    
    def _add_polychrome_destroy_others(self, context: ConsumableContext) -> UseResult:
        """Hex: Add Polychrome to random joker, destroy all others."""
        if not context.jokers:
            return UseResult(False, "No jokers to modify")
        
        # Pick random joker
        target = random.choice(context.jokers)
        target.edition = 3  # Polychrome
        
        # Destroy all others
        destroyed_count = len(context.jokers) - 1
        context.jokers[:] = [target]  # Keep only the target
        
        result = UseResult(True, f"Added Polychrome to {target.name}, destroyed {destroyed_count} other jokers")
        return result


# --- SINGLETON INSTANCE ---
# Use this in BalatroEnv for consistent state (last_used tracking)
consumable_handler = ConsumableHandler()
