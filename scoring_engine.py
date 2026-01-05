from enum import Enum
from typing import List, Dict, Tuple
from collections import Counter
import numpy as np

# We assume Card objects have: .rank (int 2-14), .suit (int 0-3)
# and methods: .get_total_chips(), .get_total_mult(), .get_total_x_mult()

class HandType(Enum):
    """Poker hand types ranked from lowest to highest"""
    HIGH_CARD = 1
    PAIR = 2
    TWO_PAIR = 3
    THREE_OF_A_KIND = 4
    STRAIGHT = 5
    FLUSH = 6
    FULL_HOUSE = 7
    FOUR_OF_A_KIND = 8
    STRAIGHT_FLUSH = 9
    ROYAL_FLUSH = 10
    FIVE_OF_A_KIND = 11
    FLUSH_HOUSE = 12  # Specific to Balatro, not standard poker
    FLUSH_FIVE = 13  # Specific to Balatro, not standard poker

# Base chips and multipliers for each hand type
BASE_SCORES = {
    HandType.HIGH_CARD: {"chips": 5, "mult": 1},
    HandType.PAIR: {"chips": 10, "mult": 2},
    HandType.TWO_PAIR: {"chips": 20, "mult": 2},
    HandType.THREE_OF_A_KIND: {"chips": 30, "mult": 3},
    HandType.STRAIGHT: {"chips": 30, "mult": 4},
    HandType.FLUSH: {"chips": 35, "mult": 4},
    HandType.FULL_HOUSE: {"chips": 40, "mult": 4},
    HandType.FOUR_OF_A_KIND: {"chips": 60, "mult": 7},
    HandType.STRAIGHT_FLUSH: {"chips": 100, "mult": 8},
    HandType.ROYAL_FLUSH: {"chips": 100, "mult": 8},
    HandType.FIVE_OF_A_KIND: {"chips": 120, "mult": 12},
    HandType.FLUSH_HOUSE: {"chips": 140, "mult": 14},
    HandType.FLUSH_FIVE: {"chips": 160, "mult": 16},
}

class ScoringEngine:
    """
    Scoring engine for Balatro that calculates hand scores.
    Adapted to work with DeckManager Card objects.
    """
    
    def __init__(self):
        self.hand_level_bonuses = {hand_type: {"chips": 0, "mult": 0} for hand_type in HandType}
        self.planet_upgrades = {hand_type: 0 for hand_type in HandType}
    
    def is_flush(self, cards: List, min_count: int = 5) -> bool:
        """Check if enough cards are the same suit (default 5, Four Fingers makes it 4)"""
        if len(cards) < min_count:
            return False
        # Count suits and check if any suit has >= min_count cards
        suits = [card.suit for card in cards]
        suit_counts = Counter(suits)
        return any(count >= min_count for count in suit_counts.values())
    
    def is_straight(self, cards: List, min_count: int = 5, gap_tolerance: int = 1) -> Tuple[bool, List]:
        """Check if cards form a straight, returns (is_straight, scoring_cards)
        
        Args:
            cards: List of card objects
            min_count: Minimum cards needed for straight (default 5, Four Fingers makes it 4)
            gap_tolerance: Max gap between consecutive ranks (default 1, Shortcut makes it 2)
        """
        if len(cards) < min_count:
            return False, []
        
        # Get unique ranks sorted
        ranks = [card.rank for card in cards]
        rank_indices = sorted(list(set(ranks)))
        
        # Check for straights with gap tolerance
        # gap_tolerance=1 means consecutive (normal), gap_tolerance=2 means can skip 1 rank
        if len(rank_indices) >= min_count:
            # Try to find min_count cards that form a valid straight with gap tolerance
            for start_idx in range(len(rank_indices)):
                straight_ranks = [rank_indices[start_idx]]
                for next_idx in range(start_idx + 1, len(rank_indices)):
                    gap = rank_indices[next_idx] - straight_ranks[-1]
                    if 1 <= gap <= gap_tolerance:
                        straight_ranks.append(rank_indices[next_idx])
                        if len(straight_ranks) >= min_count:
                            # Found a valid straight
                            scoring_cards = []
                            for rank in straight_ranks[:min_count]:
                                for card in cards:
                                    if card.rank == rank and card not in scoring_cards:
                                        scoring_cards.append(card)
                                        break
                            return True, scoring_cards
                    elif gap > gap_tolerance:
                        break  # Gap too large, start over
        
        # Check for Ace Low Straight (Ace, 2, 3, 4, 5) -> Ranks: [14, 2, 3, 4, 5]
        # Only for standard gap_tolerance=1
        if gap_tolerance == 1:
            wheel_needed = min_count  # Usually 5, or 4 with Four Fingers
            wheel_ranks = [14, 2, 3, 4, 5][:wheel_needed] if wheel_needed <= 5 else [14, 2, 3, 4, 5]
            wheel_target = set(wheel_ranks)
            current_ranks_set = set(ranks)
            
            if wheel_target.issubset(current_ranks_set):
                scoring_cards = []
                # Order: 5, 4, 3, 2, A for consistency
                for idx in sorted(wheel_ranks, reverse=True):
                    if idx == 14:  # Put Ace at end
                        continue
                    for card in cards:
                        if card.rank == idx and card not in scoring_cards:
                            scoring_cards.append(card)
                            break
                # Add Ace last
                for card in cards:
                    if card.rank == 14 and card not in scoring_cards:
                        scoring_cards.append(card)
                        break
                return True, scoring_cards
        
        return False, []
    
    def get_rank_counts(self, cards: List) -> Counter:
        """Get count of each rank in the hand"""
        ranks = [card.rank for card in cards]
        return Counter(ranks)
    
    def _get_cards_by_rank_count(self, cards: List, rank_counts: Counter, target_count: int) -> List:
        """Helper: Get card objects that appear target_count times"""
        # Find ranks that appear enough times
        target_ranks = [rank for rank, count in rank_counts.items() if count >= target_count]
        if not target_ranks:
            return []
        
        # If multiple sets (e.g. two pair), prefer higher rank
        target_rank = max(target_ranks)
        
        scoring_cards = []
        for card in cards:
            if card.rank == target_rank and len(scoring_cards) < target_count:
                scoring_cards.append(card)
        return scoring_cards

    def identify_hand(self, cards: List, modifiers: Dict = None) -> Tuple[HandType, List]:
        """
        Identify the best poker hand.
        """
        if not cards:
            return HandType.HIGH_CARD, []
        
        # Default Modifiers
        if modifiers is None:
            modifiers = {}

        flush_req = modifiers.get("flush_needed", 5)
        straight_req = modifiers.get("straight_needed", 5)
        straight_gap = modifiers.get("straight_gap", 1)
        
        # Sort cards by rank descending (Ace=14 is highest)
        cards.sort(key=lambda c: c.rank, reverse=True)
        
        rank_counts = self.get_rank_counts(cards)
        count_values = sorted(rank_counts.values(), reverse=True)

        is_flush_hand = self.is_flush(cards, min_count = flush_req)
        is_straight_hand, straight_cards = self.is_straight(cards, min_count=straight_req, gap_tolerance=straight_gap)
        
        # 1. Five of a Kind
        if count_values and count_values[0] >= 5:
            return HandType.FIVE_OF_A_KIND, self._get_cards_by_rank_count(cards, rank_counts, 5)
        
        # 2. Straight Flush / Royal Flush
        if is_flush_hand and is_straight_hand:
            # Check for Royal (Ace, K, Q, J, 10) -> Ranks 14, 13, 12, 11, 10
            ranks = [c.rank for c in straight_cards]
            if set(ranks) == {14, 13, 12, 11, 10}:
                return HandType.ROYAL_FLUSH, straight_cards
            return HandType.STRAIGHT_FLUSH, straight_cards
        
        # 3. Four of a Kind
        if count_values and count_values[0] >= 4:
            return HandType.FOUR_OF_A_KIND, self._get_cards_by_rank_count(cards, rank_counts, 4)
        
        # 4. Full House
        if len(count_values) >= 2 and count_values[0] >= 3 and count_values[1] >= 2:
            three_cards = self._get_cards_by_rank_count(cards, rank_counts, 3)
            # Find the pair
            remaining = [c for c in cards if c not in three_cards]
            remaining_counts = self.get_rank_counts(remaining)
            two_cards = self._get_cards_by_rank_count(remaining, remaining_counts, 2)
            return HandType.FULL_HOUSE, three_cards + two_cards
        
        # 5. Flush
        if is_flush_hand:
            return HandType.FLUSH, cards[:flush_req]
        
        # 6. Straight
        if is_straight_hand:
            return HandType.STRAIGHT, straight_cards
        
        # 7. Three of a Kind
        if count_values and count_values[0] >= 3:
            return HandType.THREE_OF_A_KIND, self._get_cards_by_rank_count(cards, rank_counts, 3)
        
        # 8. Two Pair
        if len(count_values) >= 2 and count_values[0] >= 2 and count_values[1] >= 2:
            # Identify the two ranks
            pairs = [rank for rank, count in rank_counts.items() if count >= 2]
            pairs.sort(reverse=True) # Highest pairs first
            scoring_cards = []
            for rank in pairs[:2]:
                cards_added = 0
                for card in cards:
                    if card.rank == rank and cards_added < 2:
                        scoring_cards.append(card)
                        cards_added += 1
            return HandType.TWO_PAIR, scoring_cards
        
        # 9. Pair
        if count_values and count_values[0] >= 2:
            return HandType.PAIR, self._get_cards_by_rank_count(cards, rank_counts, 2)
        
        # 10. High Card
        return HandType.HIGH_CARD, [cards[0]]
    
    def calculate_score(self, cards: List, jokers: List = None) -> Tuple[int, str]:
        """
        Calculates the score for the given cards.
        Returns: (Total Score, Hand Name)
        
        Args:
            cards: List of Card objects being played
            jokers: List of Joker objects to apply bonuses from
        """
        if not cards:
            return 0, "None"
        
        if jokers is None:
            jokers = []

        hand_type, scoring_cards = self.identify_hand(cards)
        hand_name_str = hand_type.name.replace("_", " ").title()
        
        # 1. Base Stats
        base = BASE_SCORES[hand_type]
        base_chips = base["chips"]
        base_mult = base["mult"]
        
        # 2. Planet Upgrades & Level Bonuses
        level_bonus = self.hand_level_bonuses[hand_type]
        planet_level = self.planet_upgrades[hand_type]
        
        # Planet levels add +10 Chips / +1 Mult per level (Standard)
        current_chips = base_chips + level_bonus["chips"] + (planet_level * 10)
        current_mult = base_mult + level_bonus["mult"] + (planet_level * 1)
        
        # 3. Card Calculations (Scoring Cards Only)
        # Note: In Balatro, only scoring cards (e.g. the pair in a pair hand) 
        # contribute their chips/mult, unless "Splash" joker is active.
        
        global_x_mult = 1.0

        for card in scoring_cards:
            # Card objects handle their own Foil/Bonus math
            current_chips += card.get_total_chips() 
            current_mult += card.get_total_mult()   
            global_x_mult *= card.get_total_x_mult()

        # 4. Apply Joker Bonuses
        for joker in jokers:
            # Get joker attributes directly from object
            joker_type = getattr(joker, 'effect_type', 0)  # EffectType.PASSIVE = 0
            
            # PASSIVE jokers: Always apply their bonus
            if joker_type == 0:  # EffectType.PASSIVE
                current_chips += getattr(joker, 'base_chips', 0)
                current_mult += getattr(joker, 'base_mult', 0)
                global_x_mult *= getattr(joker, 'base_x_mult', 1.0)
            
            # SUIT_BASED jokers: +mult per matching suit in played cards
            elif joker_type == 2:  # EffectType.SUIT_BASED
                suit_req = getattr(joker, 'suit_req', -1)
                matching_cards = sum(1 for c in scoring_cards if c.suit == suit_req)
                current_mult += getattr(joker, 'base_mult', 0) * matching_cards
            
            # HAND_BASED jokers: Bonus if specific hand type is played
            elif joker_type == 3:  # EffectType.HAND_BASED
                hand_req = getattr(joker, 'hand_req', '')
                if hand_req and hand_req.upper().replace(' ', '_') == hand_type.name:
                    current_chips += getattr(joker, 'base_chips', 0)
                    current_mult += getattr(joker, 'base_mult', 0)
            
            # MODIFIER jokers: Conditional bonuses
            elif joker_type == 4:  # EffectType.MODIFIER
                # Half Joker: +20 Mult if <= 3 cards played
                joker_id = getattr(joker, 'id', 0)
                if joker_id == 15 and len(cards) <= 3:
                    current_mult += getattr(joker, 'base_mult', 0)

        # 5. Final Math
        total_score = current_chips * current_mult * global_x_mult
        
        return int(total_score), hand_name_str
    
    def apply_planet_card(self, hand_type_str: str):
        """
        Apply a planet card upgrade.
        Input: String name (e.g. 'Flush') or HandType
        """
        # Convert string to Enum if needed
        target_type = None
        if isinstance(hand_type_str, HandType):
            target_type = hand_type_str
        else:
            # Try to match string to Enum
            norm_str = hand_type_str.upper().replace(" ", "_")
            if norm_str in HandType.__members__:
                target_type = HandType[norm_str]
        
        if target_type:
            self.planet_upgrades[target_type] += 1
