import numpy as np
import random

# --- ENCODING CONSTANTS ---
class EffectType:
    PASSIVE = 0       
    SCALING = 1       
    SUIT_BASED = 2    
    HAND_BASED = 3    
    MODIFIER = 4      
    COPY = 5          
    ECONOMY = 6       

class EffectTarget:
    GLOBAL = 0        
    PLAYED_CARDS = 1  
    HELD_CARDS = 2    
    LEFT_JOKER = 3    
    RIGHT_JOKER = 4   

# --- JOKER DEFINITIONS ---
JOKER_DEFINITIONS = {
    # --- COMMON ---
    "Joker": {
        "id": 1, "rarity": 1, "cost": 2, 
        "chips": 0, "mult": 4, "x_mult": 1.0, 
        "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL,
        "desc": "+4 Mult"
    },
    "Greedy Joker": {
        "id": 2, "rarity": 1, "cost": 5, 
        "chips": 0, "mult": 4, "x_mult": 1.0, 
        "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS,
        "suit_req": 3, # Diamonds
        "desc": "+4 Mult per Diamond"
    },
    "Lusty Joker": {
        "id": 3, "rarity": 1, "cost": 5, 
        "chips": 0, "mult": 4, "x_mult": 1.0, 
        "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS,
        "suit_req": 1, # Hearts
        "desc": "+4 Mult per Heart"
    },
    "Sly Joker": {
        "id": 10, "rarity": 1, "cost": 3, 
        "chips": 50, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL,
        "hand_req": "PAIR",
        "desc": "+50 Chips if Pair"
    },
    "Half Joker": {
        "id": 15, "rarity": 1, "cost": 4, 
        "chips": 0, "mult": 20, "x_mult": 1.0, 
        "type": EffectType.MODIFIER, "target": EffectTarget.PLAYED_CARDS,
        "desc": "+20 Mult if <= 3 cards played"
    },
    "Banner": {
        "id": 20, "rarity": 1, "cost": 5, 
        "chips": 40, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.SCALING, "target": EffectTarget.GLOBAL,
        "desc": "+40 Chips per discard left"
    },

    # --- UNCOMMON ---
    "Gros Michel": {
        "id": 30, "rarity": 1, "cost": 5, 
        "chips": 0, "mult": 15, "x_mult": 1.0, 
        "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL,
        "perishable": True,
        "desc": "+15 Mult, 1/6 chance to die"
    },
    "Ride the Bus": {
        "id": 31, "rarity": 1, "cost": 5, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.SCALING, "target": EffectTarget.GLOBAL,
        "scaling_inc": 1,
        "desc": "+1 Mult per consecutive hand without face cards"
    },
    "Runner": {
        "id": 32, "rarity": 1, "cost": 5, 
        "chips": 10, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.SCALING, "target": EffectTarget.GLOBAL,
        "scaling_inc": 10,
        "desc": "+10 Chips if Straight played"
    },
    "Constellation": {
        "id": 33, "rarity": 2, "cost": 6, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.SCALING, "target": EffectTarget.GLOBAL,
        "scaling_inc": 0.1,
        "desc": "x0.1 Mult per Planet card used"
    },

    # --- RARE ---
    "Cavendish": {
        "id": 50, "rarity": 1, "cost": 5, 
        "chips": 0, "mult": 0, "x_mult": 3.0, 
        "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL,
        "perishable": True,
        "desc": "x3 Mult, 1/1000 chance to die"
    },
    "Card Sharp": {
        "id": 51, "rarity": 2, "cost": 6, 
        "chips": 0, "mult": 0, "x_mult": 3.0, 
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "x3 Mult if hand type played this round"
    },
    "Blueprint": {
        "id": 60, "rarity": 3, "cost": 10, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.COPY, "target": EffectTarget.RIGHT_JOKER,
        "desc": "Copies ability of Joker to the right"
    },
    "Brainstorm": {
        "id": 61, "rarity": 3, "cost": 10, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.COPY, "target": EffectTarget.LEFT_JOKER,
        "desc": "Copies ability of leftmost Joker"
    },

    # --- LEGENDARY / RULE BENDERS ---
    "Four Fingers": {
        "id": 80, "rarity": 2, "cost": 6, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "Flush/Straight needs 4 cards"
    },
    "Shortcut": {
        "id": 81, "rarity": 2, "cost": 6, 
        "chips": 0, "mult": 0, "x_mult": 1.0, 
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "Straights can make gaps of 1 rank"
    }
}

# --- ADDITIONAL JOKER DEFINITIONS FOR MODIFIERS ---
# Add these to JOKER_DEFINITIONS for completeness
JOKER_DEFINITIONS.update({
    "Juggler": {
        "id": 90, "rarity": 1, "cost": 4,
        "chips": 0, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+1 Hand Size"
    },
    "Troubadour": {
        "id": 91, "rarity": 2, "cost": 6,
        "chips": 0, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+2 Hand Size, -1 Consumable Slot"
    },
    "Gluttonous Joker": {
        "id": 92, "rarity": 2, "cost": 5,
        "chips": 0, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+2 Consumable Slots"
    },
    "Drunkard": {
        "id": 93, "rarity": 1, "cost": 4,
        "chips": 0, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+1 Discard, -1 Hand Size"
    },
    "Turtle Bean": {
        "id": 94, "rarity": 2, "cost": 6,
        "chips": 0, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+5 Hand Size (decreases each round)"
    },
    "Stuntman": {
        "id": 95, "rarity": 2, "cost": 7,
        "chips": 250, "mult": 0, "x_mult": 1.0,
        "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL,
        "desc": "+250 Chips, -2 Hand Size"
    }
})

class Joker:
    def __init__(self, name, edition=0):
        self.name = name
        self.edition = edition # 0:None, 1:Foil, 2:Holo, 3:Poly, 4:Neg
        
        stats = JOKER_DEFINITIONS.get(name, {
            "id": 0, "chips": 0, "mult": 0, "x_mult": 1.0, 
            "type": 0, "target": 0, "cost": 0, "rarity": 1
        })
        
        self.id = stats["id"]
        self.rarity = stats["rarity"]
        self.cost = stats["cost"]
        
        self.base_chips = stats["chips"]
        self.base_mult = stats["mult"]
        self.base_x_mult = stats["x_mult"]
        
        self.effect_type = stats["type"]
        self.effect_target = stats["target"]
        
        self.suit_req = stats.get("suit_req", None)
        self.hand_req = stats.get("hand_req", None)
        self.scaling_inc = stats.get("scaling_inc", 0)
        
        self.sell_value = self.cost // 2
        self.counter = 0 

    def to_vector(self):
        """
        Returns the 9-element numpy array for the Observation Space.
        Shape: (9,)
        0: ID
        1: Edition
        2: +Chips
        3: +Mult
        4: xMult
        5: Sell Value
        6: Counter (Accumulated Stats)
        7: Effect_Type
        8: Effect_Target
        """
        # Calculate current effective stats for Vector representation
        current_chips = self.base_chips
        current_mult = self.base_mult
        current_x_mult = self.base_x_mult 

        # Apply Scaling Logic to Vector View (Visual only)
        if self.name == "Ride the Bus":
            current_mult += self.counter
        elif self.name == "Runner":
            current_chips += self.counter
        elif self.name == "Constellation":
            # Correctly display xMult scaling
            current_x_mult += self.counter

        # Apply Edition Bonuses
        e_chips, e_mult, e_xmult = self.calculate_edition_bonus()
        
        return np.array([
            float(self.id),
            float(self.edition),
            float(current_chips + e_chips),
            float(current_mult + e_mult),
            float(current_x_mult * e_xmult), 
            float(self.sell_value),      # Index 5: Always Sell Value
            float(self.counter),         # Index 6: Always Counter
            float(self.effect_type),     # Index 7
            float(self.effect_target)    # Index 8
        ], dtype=np.float32)

    def calculate_edition_bonus(self):
        chips, mult, x_mult = 0, 0, 1.0
        if self.edition == 1: chips = 50
        elif self.edition == 2: mult = 10
        elif self.edition == 3: x_mult = 1.5
        return chips, mult, x_mult

    def trigger(self, context, index=0):
        """
        Calculates the actual score contribution during gameplay.
        """
        chips, mult, x_mult = 0, 0, 1.0
        
        # Prevent recursion loop for Blueprint (Legacy check)
        if context.get("no_copy", False) and self.effect_type == EffectType.COPY:
            return 0, 0, 1.0

        # --- LOGIC HANDLING ---
        
        # 1. PASSIVE / FLAT
        if self.effect_type == EffectType.PASSIVE:
            chips = self.base_chips
            mult = self.base_mult
            x_mult = self.base_x_mult

        # 2. SUIT BASED
        elif self.effect_type == EffectType.SUIT_BASED:
            for card in context["scoring_cards"]:
                if card.suit == self.suit_req:
                    mult += self.base_mult
                    chips += self.base_chips

        # 3. HAND BASED
        elif self.effect_type == EffectType.HAND_BASED:
            if context["hand_type"].name == self.hand_req:
                chips += self.base_chips
                mult += self.base_mult

        # 4. SCALING / COUNTER BASED
        elif self.effect_type == EffectType.SCALING:
            if self.name == "Ride the Bus":
                has_face = any(c.rank in (11, 12, 13) for c in context["scoring_cards"])
                if has_face:
                    self.counter = 0 # Reset
                    mult = self.base_mult # No bonus on reset
                else:
                    self.counter += self.scaling_inc # Grow
                    mult = self.base_mult + self.counter + 1 # +1 base for consecutive hands
                
            elif self.name == "Runner":
                if context["hand_type"].name == "STRAIGHT":
                    self.counter += self.scaling_inc
                chips = self.base_chips + self.counter
                
            elif self.name == "Constellation":
                # Only scales via Shop action (Planet card), logic handled there
                x_mult = self.base_x_mult + self.counter
                
            elif self.name == "Banner":
                # Dynamic calculation, not stored in counter
                discards = context["game_state"].get("discards_left", 0)
                chips = self.base_chips * discards

        # 5. CONDITIONAL MODIFIERS
        elif self.effect_type == EffectType.MODIFIER:
            if self.name == "Half Joker":
                if len(context["played_cards"]) <= 3:
                    mult = self.base_mult
            elif self.name == "Card Sharp":
                # Card Sharp: x3 Mult if hand type already played this round
                # Full logic requires hand history tracking; for now return base xMult
                x_mult = self.base_x_mult

        # 6. COPY (Blueprint)
        elif self.effect_type == EffectType.COPY:
            target_idx = -1
            if self.name == "Blueprint": target_idx = index + 1
            elif self.name == "Brainstorm": target_idx = 0 # Simplified
            
            jokers = context.get("jokers", [])
            
            # Robust Recursion Guard:
            # 1. Check index bounds
            # 2. Prevent targeting self
            # 3. Prevent targeting another COPY joker
            if 0 <= target_idx < len(jokers):
                target_joker = jokers[target_idx]
                if target_joker is not self and target_joker.effect_type != EffectType.COPY:
                    # Temporarily set a recursion guard flag, ensuring it is cleaned up even if an exception occurs.
                    had_no_copy = "no_copy" in context
                    prev_no_copy = context.get("no_copy")
                    context["no_copy"] = True
                    try:
                        c, m, xm = target_joker.trigger(context, target_idx)
                        chips += c
                        mult += m
                        x_mult *= xm
                    finally:
                        if had_no_copy:
                            context["no_copy"] = prev_no_copy
                        else:
                            context.pop("no_copy", None)

        # --- APPLY EDITIONS ---
        ec, em, exm = self.calculate_edition_bonus()
        
        # FINAL MATH:
        # Base logic already populated chips/mult/x_mult variables above.
        # Edition bonuses are additive (chips/mult) or multiplicative (xMult).
        return chips + ec, mult + em, x_mult * exm

    def __repr__(self):
        val_str = ""
        if self.counter > 0: val_str = f"({self.counter})"
        return f"[{self.name}{val_str}]"

    def get_rule_modifiers(self):
        """
        Returns a dict of rule modifications this Joker provides.
        Used for stateless recalculation of game limits each step.
        
        Returns:
            dict with keys: 'joker_slots', 'consumable_slots', 'hand_size'
        """
        mods = {"joker_slots": 0, "consumable_slots": 0, "hand_size": 0}
        
        # Negative Jokers always grant +1 joker slot
        if self.edition == 4:  # Negative edition
            mods["joker_slots"] += 1
            
        # Joker-specific modifiers (from Balatro game)
        if self.name == "Juggler":
            mods["hand_size"] += 1
        elif self.name == "Troubadour":
            mods["hand_size"] += 2
            mods["consumable_slots"] -= 1
        elif self.name == "Gluttonous Joker":
            mods["consumable_slots"] += 2
        elif self.name == "Drunkard":
            mods["hand_size"] -= 1
        elif self.name == "Turtle Bean":
            mods["hand_size"] += 5  # Decays over time, simplified here
        elif self.name == "Stuntman":
            mods["hand_size"] -= 2
            
        return mods


