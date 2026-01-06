import numpy as np
import random
from enum import IntEnum
from typing import List, Dict, Optional, Any
from jokers import Joker, JOKER_DEFINITIONS, EffectType


# --- ITEM TYPE ENCODING ---
class ItemType(IntEnum):
    EMPTY = 0
    JOKER = 1
    TAROT = 2
    PLANET = 3
    SPECTRAL = 4
    VOUCHER = 5
    BOOSTER = 6


# --- VOUCHER DEFINITIONS ---
# All 32 vouchers (16 pairs: base + upgraded)
# Base vouchers cost $10, Upgraded cost $10
# Upgraded vouchers require the base voucher to be owned
VOUCHER_DEFINITIONS = {
    # --- SHOP SLOTS ---
    "Overstock": {
        "id": 1, "tier": 1, "cost": 10, "requires": None,
        "effect": "shop_slots", "value": 1,
        "desc": "+1 card slot in shop (to 3)"
    },
    "Overstock Plus": {
        "id": 2, "tier": 2, "cost": 10, "requires": "Overstock",
        "effect": "shop_slots", "value": 1,
        "desc": "+1 card slot in shop (to 4)"
    },
    
    # --- SHOP DISCOUNT ---
    "Clearance Sale": {
        "id": 3, "tier": 1, "cost": 10, "requires": None,
        "effect": "shop_discount", "value": 0.25,
        "desc": "All cards/packs 25% off"
    },
    "Liquidation": {
        "id": 4, "tier": 2, "cost": 10, "requires": "Clearance Sale",
        "effect": "shop_discount", "value": 0.25,
        "desc": "All cards/packs 50% off total"
    },
    
    # --- EDITION APPEARANCE ---
    "Hone": {
        "id": 5, "tier": 1, "cost": 10, "requires": None,
        "effect": "edition_rate", "value": 2.0,
        "desc": "Foil/Holo/Poly appear 2X more"
    },
    "Glow Up": {
        "id": 6, "tier": 2, "cost": 10, "requires": "Hone",
        "effect": "edition_rate", "value": 2.0,
        "desc": "Foil/Holo/Poly appear 4X more"
    },
    
    # --- REROLL COST ---
    "Reroll Surplus": {
        "id": 7, "tier": 1, "cost": 10, "requires": None,
        "effect": "reroll_discount", "value": 2,
        "desc": "Rerolls cost $2 less"
    },
    "Reroll Glut": {
        "id": 8, "tier": 2, "cost": 10, "requires": "Reroll Surplus",
        "effect": "reroll_discount", "value": 2,
        "desc": "Rerolls cost $4 less total"
    },
    
    # --- CONSUMABLE SLOTS ---
    "Crystal Ball": {
        "id": 9, "tier": 1, "cost": 10, "requires": None,
        "effect": "consumable_slots", "value": 1,
        "desc": "+1 consumable slot"
    },
    "Omen Globe": {
        "id": 10, "tier": 2, "cost": 10, "requires": "Crystal Ball",
        "effect": "spectral_in_arcana", "value": 0.2,
        "desc": "Spectral can appear in Arcana Packs"
    },
    
    # --- TELESCOPE/OBSERVATORY ---
    "Telescope": {
        "id": 11, "tier": 1, "cost": 10, "requires": None,
        "effect": "celestial_targeting", "value": 1,
        "desc": "Celestial Packs contain most played hand Planet"
    },
    "Observatory": {
        "id": 12, "tier": 2, "cost": 10, "requires": "Telescope",
        "effect": "planet_mult", "value": 1.5,
        "desc": "Held Planet cards give X1.5 Mult"
    },
    
    # --- HANDS PER ROUND ---
    "Grabber": {
        "id": 13, "tier": 1, "cost": 10, "requires": None,
        "effect": "hands_per_round", "value": 1,
        "desc": "+1 hand per round"
    },
    "Nacho Tong": {
        "id": 14, "tier": 2, "cost": 10, "requires": "Grabber",
        "effect": "hands_per_round", "value": 1,
        "desc": "+2 hands per round total"
    },
    
    # --- DISCARDS PER ROUND ---
    "Wasteful": {
        "id": 15, "tier": 1, "cost": 10, "requires": None,
        "effect": "discards_per_round", "value": 1,
        "desc": "+1 discard per round"
    },
    "Recyclomancy": {
        "id": 16, "tier": 2, "cost": 10, "requires": "Wasteful",
        "effect": "discards_per_round", "value": 1,
        "desc": "+2 discards per round total"
    },
    
    # --- TAROT FREQUENCY ---
    "Tarot Merchant": {
        "id": 17, "tier": 1, "cost": 10, "requires": None,
        "effect": "tarot_rate", "value": 2.0,
        "desc": "Tarot cards appear 2X in shop"
    },
    "Tarot Tycoon": {
        "id": 18, "tier": 2, "cost": 10, "requires": "Tarot Merchant",
        "effect": "tarot_rate", "value": 2.0,
        "desc": "Tarot cards appear 4X in shop"
    },
    
    # --- PLANET FREQUENCY ---
    "Planet Merchant": {
        "id": 19, "tier": 1, "cost": 10, "requires": None,
        "effect": "planet_rate", "value": 2.0,
        "desc": "Planet cards appear 2X in shop"
    },
    "Planet Tycoon": {
        "id": 20, "tier": 2, "cost": 10, "requires": "Planet Merchant",
        "effect": "planet_rate", "value": 2.0,
        "desc": "Planet cards appear 4X in shop"
    },
    
    # --- INTEREST CAP ---
    "Seed Money": {
        "id": 21, "tier": 1, "cost": 10, "requires": None,
        "effect": "interest_cap", "value": 10,
        "desc": "Interest cap raised to $10"
    },
    "Money Tree": {
        "id": 22, "tier": 2, "cost": 10, "requires": "Seed Money",
        "effect": "interest_cap", "value": 20,
        "desc": "Interest cap raised to $20"
    },
    
    # --- BLANK/ANTIMATTER ---
    "Blank": {
        "id": 23, "tier": 1, "cost": 10, "requires": None,
        "effect": "none", "value": 0,
        "desc": "Does nothing?"
    },
    "Antimatter": {
        "id": 24, "tier": 2, "cost": 10, "requires": "Blank",
        "effect": "joker_slots", "value": 1,
        "desc": "+1 Joker slot"
    },
    
    # --- PLAYING CARDS IN SHOP ---
    "Magic Trick": {
        "id": 25, "tier": 1, "cost": 10, "requires": None,
        "effect": "cards_in_shop", "value": 1,
        "desc": "Playing cards can be bought in shop"
    },
    "Illusion": {
        "id": 26, "tier": 2, "cost": 10, "requires": "Magic Trick",
        "effect": "enhanced_cards_in_shop", "value": 1,
        "desc": "Shop cards may have Enhancement/Edition"
    },
    
    # --- ANTE REDUCTION ---
    "Hieroglyph": {
        "id": 27, "tier": 1, "cost": 10, "requires": None,
        "effect": "ante_reduction", "value": 1,
        "desc": "-1 Ante, -1 hand per round"
    },
    "Petroglyph": {
        "id": 28, "tier": 2, "cost": 10, "requires": "Hieroglyph",
        "effect": "ante_reduction", "value": 1,
        "desc": "-2 Ante total, -1 discard per round"
    },
    
    # --- BOSS BLIND REROLL ---
    "Director's Cut": {
        "id": 29, "tier": 1, "cost": 10, "requires": None,
        "effect": "boss_reroll", "value": 1,
        "desc": "Reroll Boss Blind 1 time, $10"
    },
    "Retcon": {
        "id": 30, "tier": 2, "cost": 10, "requires": "Director's Cut",
        "effect": "boss_reroll_unlimited", "value": 1,
        "desc": "Reroll Boss Blind unlimited, $10"
    },
    
    # --- HAND SIZE ---
    "Paint Brush": {
        "id": 31, "tier": 1, "cost": 10, "requires": None,
        "effect": "hand_size", "value": 1,
        "desc": "+1 hand size"
    },
    "Palette": {
        "id": 32, "tier": 2, "cost": 10, "requires": "Paint Brush",
        "effect": "hand_size", "value": 1,
        "desc": "+2 hand size total"
    },
}


# --- CONSUMABLE DEFINITIONS ---
CONSUMABLE_DEFINITIONS = {
    # --- TAROT CARDS ---
    "The Fool": {
        "id": 1, "type": ItemType.TAROT, "cost": 3,
        "action": "copy_last_tarot",
        "desc": "Creates copy of last Tarot/Planet used"
    },
    "The Magician": {
        "id": 2, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_lucky", "targets": 2,
        "desc": "Enhances up to 2 cards to Lucky"
    },
    "The High Priestess": {
        "id": 3, "type": ItemType.TAROT, "cost": 3,
        "action": "spawn_planets", "targets": 2,
        "desc": "Creates up to 2 random Planet cards"
    },
    "The Empress": {
        "id": 4, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_mult", "targets": 2,
        "desc": "Enhances up to 2 cards to +4 Mult"
    },
    "The Emperor": {
        "id": 5, "type": ItemType.TAROT, "cost": 3,
        "action": "spawn_tarots", "targets": 2,
        "desc": "Creates up to 2 random Tarot cards"
    },
    "The Hierophant": {
        "id": 6, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_bonus", "targets": 2,
        "desc": "Enhances up to 2 cards to +30 Chips"
    },
    "The Lovers": {
        "id": 7, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_wild", "targets": 1,
        "desc": "Enhances 1 card to Wild"
    },
    "The Chariot": {
        "id": 8, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_steel", "targets": 1,
        "desc": "Enhances 1 card to Steel"
    },
    "Justice": {
        "id": 9, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_glass", "targets": 1,
        "desc": "Enhances 1 card to Glass"
    },
    "The Hermit": {
        "id": 10, "type": ItemType.TAROT, "cost": 3,
        "action": "double_money", "max": 20,
        "desc": "Doubles money (max $20)"
    },
    "Wheel of Fortune": {
        "id": 11, "type": ItemType.TAROT, "cost": 3,
        "action": "edition_joker", "chance": 0.25,
        "desc": "1 in 4 chance to add edition to Joker"
    },
    "Strength": {
        "id": 12, "type": ItemType.TAROT, "cost": 3,
        "action": "rank_up", "targets": 2,
        "desc": "Increases rank of up to 2 cards by 1"
    },
    "The Hanged Man": {
        "id": 13, "type": ItemType.TAROT, "cost": 3,
        "action": "destroy_cards", "targets": 2,
        "desc": "Destroys up to 2 cards"
    },
    "Death": {
        "id": 14, "type": ItemType.TAROT, "cost": 3,
        "action": "convert_card", "targets": 2,
        "desc": "Converts left card to right card (2 selected)"
    },
    "Temperance": {
        "id": 15, "type": ItemType.TAROT, "cost": 3,
        "action": "sell_value_money", "max": 50,
        "desc": "Gives sell value of Jokers as money (max $50)"
    },
    "The Devil": {
        "id": 16, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_gold", "targets": 1,
        "desc": "Enhances 1 card to Gold"
    },
    "The Tower": {
        "id": 17, "type": ItemType.TAROT, "cost": 3,
        "action": "enhance_stone", "targets": 1,
        "desc": "Enhances 1 card to Stone"
    },
    "The Star": {
        "id": 18, "type": ItemType.TAROT, "cost": 3,
        "action": "convert_suit", "suit": 3, "targets": 3,
        "desc": "Converts up to 3 cards to Diamonds"
    },
    "The Moon": {
        "id": 19, "type": ItemType.TAROT, "cost": 3,
        "action": "convert_suit", "suit": 2, "targets": 3,
        "desc": "Converts up to 3 cards to Clubs"
    },
    "The Sun": {
        "id": 20, "type": ItemType.TAROT, "cost": 3,
        "action": "convert_suit", "suit": 1, "targets": 3,
        "desc": "Converts up to 3 cards to Hearts"
    },
    "Judgement": {
        "id": 21, "type": ItemType.TAROT, "cost": 3,
        "action": "spawn_joker",
        "desc": "Creates a random Joker"
    },
    "The World": {
        "id": 22, "type": ItemType.TAROT, "cost": 3,
        "action": "convert_suit", "suit": 0, "targets": 3,
        "desc": "Converts up to 3 cards to Spades"
    },
    
    # --- PLANET CARDS ---
    "Mercury": {
        "id": 50, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "PAIR",
        "desc": "Levels up Pair"
    },
    "Venus": {
        "id": 51, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "THREE_OF_A_KIND",
        "desc": "Levels up Three of a Kind"
    },
    "Earth": {
        "id": 52, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "FULL_HOUSE",
        "desc": "Levels up Full House"
    },
    "Mars": {
        "id": 53, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "FOUR_OF_A_KIND",
        "desc": "Levels up Four of a Kind"
    },
    "Jupiter": {
        "id": 54, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "FLUSH",
        "desc": "Levels up Flush"
    },
    "Saturn": {
        "id": 55, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "STRAIGHT",
        "desc": "Levels up Straight"
    },
    "Uranus": {
        "id": 56, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "TWO_PAIR",
        "desc": "Levels up Two Pair"
    },
    "Neptune": {
        "id": 57, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "STRAIGHT_FLUSH",
        "desc": "Levels up Straight Flush"
    },
    "Pluto": {
        "id": 58, "type": ItemType.PLANET, "cost": 3,
        "action": "level_hand", "hand": "HIGH_CARD",
        "desc": "Levels up High Card"
    },
    "Planet X": {
        "id": 59, "type": ItemType.PLANET, "cost": 4,
        "action": "level_hand", "hand": "FIVE_OF_A_KIND",
        "desc": "Levels up Five of a Kind"
    },
    "Ceres": {
        "id": 60, "type": ItemType.PLANET, "cost": 4,
        "action": "level_hand", "hand": "FLUSH_HOUSE",
        "desc": "Levels up Flush House"
    },
    "Eris": {
        "id": 61, "type": ItemType.PLANET, "cost": 4,
        "action": "level_hand", "hand": "FLUSH_FIVE",
        "desc": "Levels up Flush Five"
    },
    
    # --- SPECTRAL CARDS ---
    "Familiar": {
        "id": 100, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "destroy_random_add_enhanced",
        "desc": "Destroy random card, add 3 enhanced face cards"
    },
    "Grim": {
        "id": 101, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "destroy_random_add_aces",
        "desc": "Destroy random card, add 2 enhanced Aces"
    },
    "Incantation": {
        "id": 102, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "destroy_random_add_numbered",
        "desc": "Destroy random card, add 4 enhanced numbered cards"
    },
    "Talisman": {
        "id": 103, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_seal", "seal": "gold", "targets": 1,
        "desc": "Add Gold Seal to 1 card"
    },
    "Aura": {
        "id": 104, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_edition_card", "targets": 1,
        "desc": "Add random edition to 1 card in hand"
    },
    "Wraith": {
        "id": 105, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "spawn_rare_joker_lose_money",
        "desc": "Create Rare Joker, set money to $0"
    },
    "Sigil": {
        "id": 106, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "convert_all_to_suit",
        "desc": "Converts all cards in hand to single random suit"
    },
    "Ouija": {
        "id": 107, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "convert_all_to_rank_minus_hand",
        "desc": "Converts all cards in hand to single rank, -1 hand size"
    },
    "Ectoplasm": {
        "id": 108, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_negative_minus_hand",
        "desc": "Add Negative to random Joker, -1 hand size"
    },
    "Immolate": {
        "id": 109, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "destroy_cards_gain_money", "targets": 5, "money": 20,
        "desc": "Destroy 5 random cards, gain $20"
    },
    "Ankh": {
        "id": 110, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "copy_joker_destroy_others",
        "desc": "Create copy of random Joker, destroy all others"
    },
    "Deja Vu": {
        "id": 111, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_seal", "seal": "red", "targets": 1,
        "desc": "Add Red Seal to 1 card"
    },
    "Hex": {
        "id": 112, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_polychrome_destroy_others",
        "desc": "Add Polychrome to random Joker, destroy all others"
    },
    "Trance": {
        "id": 113, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_seal", "seal": "blue", "targets": 1,
        "desc": "Add Blue Seal to 1 card"
    },
    "Medium": {
        "id": 114, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "add_seal", "seal": "purple", "targets": 1,
        "desc": "Add Purple Seal to 1 card"
    },
    "Cryptid": {
        "id": 115, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "duplicate_card", "targets": 1,
        "desc": "Create 2 copies of 1 card in hand"
    },
    "The Soul": {
        "id": 116, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "spawn_legendary_joker",
        "desc": "Creates a Legendary Joker"
    },
    "Black Hole": {
        "id": 117, "type": ItemType.SPECTRAL, "cost": 4,
        "action": "level_all_hands",
        "desc": "Level up all poker hands by 1"
    }
}


class Consumable:
    """
    Represents a consumable item (Tarot, Planet, Spectral).
    Provides vectorization for RL observation space.
    """
    
    def __init__(self, name: str, edition: int = 0):
        self.name = name
        self.edition = edition  # 0: None, 4: Negative (adds +1 consumable slot)
        
        stats = CONSUMABLE_DEFINITIONS.get(name, {
            "id": 0, "type": ItemType.EMPTY, "cost": 0,
            "action": "none", "desc": "Unknown"
        })
        
        self.id = stats["id"]
        self.item_type = stats["type"]
        self.cost = stats["cost"]
        self.action = stats.get("action", "none")
        self.targets_needed = stats.get("targets", 0)
        self.sell_value = max(1, self.cost // 2)
        
    def to_vector(self) -> np.ndarray:
        """
        Returns the 7-element numpy array for the Observation Space.
        Shape: (7,)
        0: ID
        1: Type (Tarot=2, Planet=3, Spectral=4)
        2: Edition
        3: Sell Value
        4: Action Type (encoded)
        5: Targets Needed
        6: Cost
        """
        # Encode action type as number
        action_encoding = {
            "none": 0,
            "enhance_lucky": 1, "enhance_mult": 2, "enhance_bonus": 3,
            "enhance_wild": 4, "enhance_steel": 5, "enhance_glass": 6,
            "enhance_gold": 7, "enhance_stone": 8,
            "convert_suit": 10, "convert_card": 11, "rank_up": 12,
            "destroy_cards": 20, "spawn_joker": 21, "spawn_tarots": 22,
            "spawn_planets": 23, "level_hand": 30, "level_all_hands": 31,
            "double_money": 40, "sell_value_money": 41, "edition_joker": 42,
            "add_seal": 50, "add_edition_card": 51, "duplicate_card": 52,
            "copy_last_tarot": 60,
        }.get(self.action, 0)
        
        return np.array([
            float(self.id),
            float(self.item_type),
            float(self.edition),
            float(self.sell_value),
            float(action_encoding),
            float(self.targets_needed),
            float(self.cost)
        ], dtype=np.float32)
    
    def get_slot_modifier(self) -> int:
        """Negative edition consumables grant +1 slot."""
        return 1 if self.edition == 4 else 0
    
    def __repr__(self):
        return f"<{self.name}>"


class Voucher:
    """
    Represents a voucher that provides permanent effects for the run.
    Vouchers are purchased from the shop and cannot be sold.
    
    Attributes:
        name: Voucher name (key in VOUCHER_DEFINITIONS)
        id: Unique identifier
        tier: 1 for base, 2 for upgraded
        cost: Purchase price ($10 for all)
        effect: Type of effect this voucher provides
        value: Numerical value of the effect
        requires: Name of base voucher required (for tier 2)
    """
    
    def __init__(self, name: str):
        self.name = name
        
        stats = VOUCHER_DEFINITIONS.get(name, {
            "id": 0, "tier": 1, "cost": 10, "requires": None,
            "effect": "none", "value": 0, "desc": "Unknown"
        })
        
        self.id = stats["id"]
        self.tier = stats["tier"]
        self.cost = stats["cost"]
        self.requires = stats.get("requires")
        self.effect = stats["effect"]
        self.value = stats["value"]
        self.desc = stats.get("desc", "")
    
    def can_purchase(self, owned_vouchers: List[str]) -> bool:
        """
        Check if this voucher can be purchased.
        Base vouchers (tier 1) always available if not owned.
        Upgraded vouchers (tier 2) require their base voucher.
        
        Args:
            owned_vouchers: List of voucher names already owned
            
        Returns:
            True if voucher can be purchased
        """
        # Already owned
        if self.name in owned_vouchers:
            return False
        
        # Base voucher - always available
        if self.tier == 1:
            return True
        
        # Upgraded voucher - check if base is owned
        return self.requires in owned_vouchers
    
    def to_vector(self) -> np.ndarray:
        """
        Returns a 6-element vector for observation space.
        Shape: (6,)
        """
        effect_encoding = {
            "none": 0, "shop_slots": 1, "shop_discount": 2,
            "edition_rate": 3, "reroll_discount": 4,
            "consumable_slots": 5, "spectral_in_arcana": 6,
            "celestial_targeting": 7, "planet_mult": 8,
            "hands_per_round": 9, "discards_per_round": 10,
            "tarot_rate": 11, "planet_rate": 12,
            "interest_cap": 13, "joker_slots": 14,
            "cards_in_shop": 15, "enhanced_cards_in_shop": 16,
            "ante_reduction": 17, "boss_reroll": 18,
            "boss_reroll_unlimited": 19, "hand_size": 20,
        }.get(self.effect, 0)
        
        return np.array([
            float(self.id),
            float(self.tier),
            float(self.cost),
            float(effect_encoding),
            float(self.value),
            1.0 if self.requires else 0.0
        ], dtype=np.float32)
    
    def __repr__(self):
        return f"<Voucher: {self.name}>"


class VoucherManager:
    """
    Manages owned vouchers and calculates their effects.
    Provides a centralized way to query active voucher bonuses.
    """
    
    def __init__(self):
        self.owned_vouchers: List[str] = []
    
    def purchase(self, voucher_name: str) -> bool:
        """
        Attempt to purchase a voucher.
        
        Args:
            voucher_name: Name of voucher to purchase
            
        Returns:
            True if purchase successful
        """
        voucher = Voucher(voucher_name)
        if voucher.can_purchase(self.owned_vouchers):
            self.owned_vouchers.append(voucher_name)
            return True
        return False
    
    def has_voucher(self, name: str) -> bool:
        """Check if a voucher is owned."""
        return name in self.owned_vouchers
    
    def get_effect_value(self, effect_type: str) -> float:
        """
        Get the total value for a specific effect type.
        Sums values from all owned vouchers with that effect.
        
        Args:
            effect_type: The effect type to query
            
        Returns:
            Total effect value (0 if no vouchers provide it)
        """
        total = 0.0
        for name in self.owned_vouchers:
            voucher = Voucher(name)
            if voucher.effect == effect_type:
                total += voucher.value
        return total
    
    def get_shop_slots_bonus(self) -> int:
        """Get bonus shop card slots from vouchers."""
        return int(self.get_effect_value("shop_slots"))
    
    def get_shop_discount(self) -> float:
        """Get total shop discount (0.0 to 0.5)."""
        return self.get_effect_value("shop_discount")
    
    def get_reroll_discount(self) -> int:
        """Get reroll cost reduction."""
        return int(self.get_effect_value("reroll_discount"))
    
    def get_consumable_slots_bonus(self) -> int:
        """Get bonus consumable slots."""
        return int(self.get_effect_value("consumable_slots"))
    
    def get_hands_bonus(self) -> int:
        """Get bonus hands per round."""
        return int(self.get_effect_value("hands_per_round"))
    
    def get_discards_bonus(self) -> int:
        """Get bonus discards per round."""
        return int(self.get_effect_value("discards_per_round"))
    
    def get_joker_slots_bonus(self) -> int:
        """Get bonus joker slots (from Antimatter)."""
        return int(self.get_effect_value("joker_slots"))
    
    def get_hand_size_bonus(self) -> int:
        """Get bonus hand size."""
        return int(self.get_effect_value("hand_size"))
    
    def get_interest_cap(self) -> int:
        """Get interest cap (default 5, can be 10 or 20)."""
        cap = self.get_effect_value("interest_cap")
        return int(cap) if cap > 0 else 5
    
    def get_tarot_rate(self) -> float:
        """Get tarot appearance multiplier (1.0 to 4.0)."""
        rate = self.get_effect_value("tarot_rate")
        return rate if rate > 0 else 1.0
    
    def get_planet_rate(self) -> float:
        """Get planet appearance multiplier (1.0 to 4.0)."""
        rate = self.get_effect_value("planet_rate")
        return rate if rate > 0 else 1.0
    
    def get_edition_rate(self) -> float:
        """Get edition appearance multiplier (1.0 to 4.0)."""
        rate = self.get_effect_value("edition_rate")
        return rate if rate > 0 else 1.0
    
    def has_observatory(self) -> bool:
        """Check if Observatory is owned (Planet cards give X1.5)."""
        return self.has_voucher("Observatory")
    
    def get_planet_mult(self) -> float:
        """Get planet mult bonus (1.0 or 1.5 with Observatory)."""
        return 1.5 if self.has_observatory() else 1.0
    
    def get_ante_reduction(self) -> int:
        """Get total ante reduction from Hieroglyph/Petroglyph."""
        return int(self.get_effect_value("ante_reduction"))
    
    def can_reroll_boss(self) -> bool:
        """Check if boss blind reroll is available."""
        return self.has_voucher("Director's Cut") or self.has_voucher("Retcon")
    
    def has_unlimited_boss_reroll(self) -> bool:
        """Check if unlimited boss rerolls (Retcon)."""
        return self.has_voucher("Retcon")
    
    def reset(self) -> None:
        """Reset all owned vouchers for new run."""
        self.owned_vouchers.clear()
    
    def set_starting_vouchers(self, vouchers: List[str]) -> None:
        """Set starting vouchers from deck configuration."""
        self.owned_vouchers = list(vouchers)
    
    def get_available_vouchers(self) -> List[str]:
        """
        Get list of vouchers available for purchase.
        Returns vouchers that aren't owned and meet requirements.
        """
        available = []
        for name in VOUCHER_DEFINITIONS.keys():
            voucher = Voucher(name)
            if voucher.can_purchase(self.owned_vouchers):
                available.append(name)
        return available
    
    def to_vector(self) -> np.ndarray:
        """
        Returns a 32-element binary vector indicating owned vouchers.
        """
        result = np.zeros(32, dtype=np.float32)
        for name in self.owned_vouchers:
            voucher = Voucher(name)
            if 1 <= voucher.id <= 32:
                result[voucher.id - 1] = 1.0
        return result


class ShopItem:
    """
    Wrapper for items displayed in the shop.
    Provides unified interface for both Jokers and Consumables.
    """
    
    def __init__(self, item, slot_index: int = 0):
        self.item = item  # Can be Joker or Consumable
        self.slot_index = slot_index
        self.is_sold = False
        
    @property
    def cost(self) -> int:
        return self.item.cost
    
    @property  
    def name(self) -> str:
        return self.item.name
    
    @property
    def item_type(self) -> ItemType:
        if isinstance(self.item, Joker):
            return ItemType.JOKER
        elif isinstance(self.item, Consumable):
            return self.item.item_type
        return ItemType.EMPTY
    
    def to_vector(self) -> np.ndarray:
        """
        Returns a 10-element vector for shop display.
        Shape: (10,)
        0: Slot Index
        1: Item Type (1=Joker, 2=Tarot, 3=Planet, 4=Spectral)
        2: Item ID
        3: Cost
        4: Rarity (for Jokers)
        5-9: Item-specific stats
        """
        if self.is_sold:
            return np.zeros(10, dtype=np.float32)
            
        base = np.array([
            float(self.slot_index),
            float(self.item_type),
            float(self.item.id),
            float(self.cost),
        ], dtype=np.float32)
        
        if isinstance(self.item, Joker):
            joker_stats = np.array([
                float(self.item.rarity),
                float(self.item.base_chips),
                float(self.item.base_mult),
                float(self.item.base_x_mult),
                float(self.item.edition),
                float(self.item.effect_type)
            ], dtype=np.float32)
        else:
            # Consumable stats
            joker_stats = np.array([
                0.0,  # No rarity
                0.0,
                0.0,
                0.0,
                float(self.item.edition),
                float(self.item.targets_needed)
            ], dtype=np.float32)
            
        return np.concatenate([base, joker_stats])


class ShopManager:
    """
    Manages shop state and provides vectorized observations for RL.
    No state persistence issues - all limits recalculated dynamically.
    """
    
    # Shop configuration
    MAX_SHOP_JOKERS = 2
    MAX_SHOP_CONSUMABLES = 2
    MAX_SHOP_VOUCHERS = 1
    MAX_SHOP_BOOSTERS = 2
    TOTAL_SHOP_SLOTS = 7  # 2 jokers + 2 consumables + 1 voucher + 2 boosters
    
    REROLL_BASE_COST = 5
    
    def __init__(self, voucher_manager: VoucherManager = None):
        self.shop_items: List[ShopItem] = []
        self.shop_voucher: Optional[Voucher] = None  # Current voucher in shop
        self.reroll_count = 0
        self.is_open = False
        self.voucher_manager = voucher_manager or VoucherManager()
        
        # Joker pool for generation (names from JOKER_DEFINITIONS)
        self.joker_pool = list(JOKER_DEFINITIONS.keys())
        
        # Consumable pools
        self.tarot_pool = [k for k, v in CONSUMABLE_DEFINITIONS.items() 
                          if v["type"] == ItemType.TAROT]
        self.planet_pool = [k for k, v in CONSUMABLE_DEFINITIONS.items() 
                           if v["type"] == ItemType.PLANET]
        self.spectral_pool = [k for k, v in CONSUMABLE_DEFINITIONS.items() 
                             if v["type"] == ItemType.SPECTRAL]
    
    @property
    def reroll_cost(self) -> int:
        base = self.REROLL_BASE_COST + self.reroll_count
        discount = self.voucher_manager.get_reroll_discount()
        return max(0, base - discount)
    
    def get_discounted_cost(self, original_cost: int) -> int:
        """Apply voucher discount to an item cost."""
        discount = self.voucher_manager.get_shop_discount()
        if discount > 0:
            return int(original_cost * (1.0 - discount))
        return original_cost
    
    def open_shop(self) -> None:
        """Opens shop and generates initial items."""
        self.is_open = True
        self.reroll_count = 0
        self.refresh_shop()
    
    def close_shop(self) -> None:
        """Closes shop and clears inventory."""
        self.is_open = False
        self.shop_items.clear()
        self.shop_voucher = None
    
    def refresh_shop(self) -> None:
        """Generates new shop items based on rarity weights."""
        self.shop_items.clear()
        slot_idx = 0
        
        # Generate Jokers (2 slots + bonus from vouchers)
        bonus_slots = self.voucher_manager.get_shop_slots_bonus()
        joker_count = self.MAX_SHOP_JOKERS
        
        for _ in range(joker_count):
            joker_name = self._weighted_joker_choice()
            joker = Joker(joker_name)
            self.shop_items.append(ShopItem(joker, slot_idx))
            slot_idx += 1
        
        # Generate Consumables (2 slots - mix of tarot/planet based on vouchers)
        consumable_count = self.MAX_SHOP_CONSUMABLES + bonus_slots
        tarot_rate = self.voucher_manager.get_tarot_rate()
        planet_rate = self.voucher_manager.get_planet_rate()
        
        for _ in range(consumable_count):
            # Weighted choice based on voucher rates
            total_weight = tarot_rate + planet_rate
            tarot_chance = tarot_rate / total_weight
            
            if random.random() < tarot_chance:
                name = random.choice(self.tarot_pool)
            else:
                name = random.choice(self.planet_pool)
            consumable = Consumable(name)
            self.shop_items.append(ShopItem(consumable, slot_idx))
            slot_idx += 1
        
        # Generate a voucher if available
        self._generate_shop_voucher()
    
    def _generate_shop_voucher(self) -> None:
        """Generate a random available voucher for the shop."""
        available = self.voucher_manager.get_available_vouchers()
        if available:
            voucher_name = random.choice(available)
            self.shop_voucher = Voucher(voucher_name)
        else:
            # All vouchers owned, show Blank if not owned
            if not self.voucher_manager.has_voucher("Blank"):
                self.shop_voucher = Voucher("Blank")
            else:
                self.shop_voucher = None
    
    def _weighted_joker_choice(self) -> str:
        """Selects a joker based on rarity weights."""
        # Simplified rarity weights
        weights = {1: 0.70, 2: 0.25, 3: 0.04, 4: 0.01}  # Common, Uncommon, Rare, Legendary
        
        # Group jokers by rarity
        by_rarity: Dict[int, List[str]] = {1: [], 2: [], 3: [], 4: []}
        for name, stats in JOKER_DEFINITIONS.items():
            rarity = stats.get("rarity", 1)
            if rarity in by_rarity:
                by_rarity[rarity].append(name)
        
        # Pick rarity first
        roll = random.random()
        cumulative = 0
        chosen_rarity = 1
        for rarity, weight in weights.items():
            cumulative += weight
            if roll < cumulative:
                chosen_rarity = rarity
                break
        
        # Pick from that rarity pool
        if by_rarity[chosen_rarity]:
            return random.choice(by_rarity[chosen_rarity])
        return random.choice(self.joker_pool)
    
    def reroll(self, current_money: int) -> tuple:
        """
        Attempts to reroll shop.
        Returns: (success: bool, new_money: int)
        """
        cost = self.reroll_cost
        if current_money >= cost:
            self.reroll_count += 1
            self.refresh_shop()
            return True, current_money - cost
        return False, current_money
    
    def purchase_item(self, slot_index: int, current_money: int) -> tuple:
        """
        Attempts to purchase item at slot_index.
        Returns: (item or None, remaining_money: int)
        
        Note: Caller must check if they have inventory space!
        """
        for shop_item in self.shop_items:
            if shop_item.slot_index == slot_index and not shop_item.is_sold:
                discounted_cost = self.get_discounted_cost(shop_item.cost)
                if current_money >= discounted_cost:
                    shop_item.is_sold = True
                    return shop_item.item, current_money - discounted_cost
                break
        return None, current_money
    
    def purchase_voucher(self, current_money: int) -> tuple:
        """
        Attempts to purchase the current shop voucher.
        Returns: (success: bool, remaining_money: int)
        """
        if self.shop_voucher is None:
            return False, current_money
        
        discounted_cost = self.get_discounted_cost(self.shop_voucher.cost)
        if current_money >= discounted_cost:
            if self.voucher_manager.purchase(self.shop_voucher.name):
                self.shop_voucher = None
                return True, current_money - discounted_cost
        return False, current_money
    
    def get_shop_vector(self, max_slots: int = 10) -> np.ndarray:
        """
        Returns vectorized shop state for observation space.
        Shape: (max_slots, 10)
        """
        result = np.zeros((max_slots, 10), dtype=np.float32)
        
        for i, shop_item in enumerate(self.shop_items):
            if i >= max_slots:
                break
            if not shop_item.is_sold:
                result[i] = shop_item.to_vector()
        
        return result
    
    def get_available_items(self) -> List[ShopItem]:
        """Returns list of items still available for purchase."""
        return [item for item in self.shop_items if not item.is_sold]


# --- UTILITY FUNCTIONS ---

def calculate_dynamic_limits(base_config: dict, jokers: List[Joker], 
                            consumables: List[Consumable]) -> dict:
    """
    Stateless recalculation of game limits based on current inventory.
    Called every step to ensure selling items removes their bonuses.
    
    Args:
        base_config: Deck configuration with base limits
        jokers: Current list of owned jokers
        consumables: Current list of owned consumables
        
    Returns:
        dict with current effective limits
    """
    # Start with base values from deck
    joker_slots = base_config.get("jokers", 5)
    consumable_slots = base_config.get("consumables", 2)
    hand_size = base_config.get("hand_size", 8)
    
    # Apply joker modifiers
    for joker in jokers:
        mods = joker.get_rule_modifiers()
        joker_slots += mods["joker_slots"]
        consumable_slots += mods["consumable_slots"]
        hand_size += mods["hand_size"]
    
    # Apply consumable modifiers (negative edition = +1 slot)
    for consumable in consumables:
        consumable_slots += consumable.get_slot_modifier()
    
    # Enforce global limits
    joker_slots = max(1, min(joker_slots, 20))
    consumable_slots = max(0, min(consumable_slots, 20))
    hand_size = max(1, min(hand_size, 20))
    
    return {
        "joker_slots": joker_slots,
        "consumable_slots": consumable_slots,
        "hand_size": hand_size
    }
