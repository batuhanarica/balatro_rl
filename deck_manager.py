import numpy as np
import random

# Constants for suits and ranks
SUITS = [0, 1, 2, 3]  # 0:Spades, 1:Hearts, 2:Clubs, 3:Diamonds
RANKS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]  # 11:J, 12:Q, 13:K, 14:A

# --- ENHANCEMENT/EDITION/SEAL CONSTANTS ---
# These match the IntEnum values in consumable_handler.py
ENHANCEMENT_NAMES = {
    0: "None", 1: "Bonus", 2: "Mult", 3: "Wild", 
    4: "Glass", 5: "Steel", 6: "Stone", 7: "Gold", 8: "Lucky"
}
EDITION_NAMES = {
    0: "None", 1: "Foil", 2: "Holo", 3: "Poly", 4: "Negative"
}
SEAL_NAMES = {
    0: "None", 1: "Red", 2: "Blue", 3: "Gold", 4: "Purple"
}


class Card:
    """
    Represents a single card in Balatro.
    Handles chip calculations and vector representation for the RL Agent.
    
    Supports modifications from Tarot/Spectral cards:
    - Enhancement: Bonus, Mult, Wild, Glass, Steel, Stone, Gold, Lucky
    - Edition: Foil, Holo, Poly, Negative
    - Seal: Red, Blue, Gold, Purple
    """
    
    def __init__(self, rank, suit, enhancement=0, edition=0, seal=0):
        self._rank = rank
        self._suit = suit
        self._enhancement = enhancement
        self._edition = edition
        self._seal = seal
        self.is_debuffed = 0  # 0:No, 1:Yes (Boss Blind logic)
    
    # --- PROPERTY GETTERS/SETTERS ---
    # These allow consumables to modify card properties safely
    
    @property
    def rank(self):
        return self._rank
    
    @rank.setter
    def rank(self, value):
        """Set rank with validation (2-14, where 14=Ace)"""
        if 2 <= value <= 14:
            self._rank = value
        else:
            # Wrap around: 15 -> 2, 1 -> 14
            self._rank = ((value - 2) % 13) + 2
    
    @property
    def suit(self):
        return self._suit
    
    @suit.setter
    def suit(self, value):
        """Set suit with validation (0-3)"""
        self._suit = value % 4
    
    @property
    def enhancement(self):
        return self._enhancement
    
    @enhancement.setter
    def enhancement(self, value):
        """Set enhancement (0-8)"""
        self._enhancement = max(0, min(8, value))
    
    @property
    def edition(self):
        return self._edition
    
    @edition.setter
    def edition(self, value):
        """Set edition (0-4)"""
        self._edition = max(0, min(4, value))
    
    @property
    def seal(self):
        return self._seal
    
    @seal.setter
    def seal(self, value):
        """Set seal (0-4)"""
        self._seal = max(0, min(4, value))
    
    # --- TYPE CHECK METHODS ---
    
    def is_face_card(self) -> bool:
        """Returns True if card is Jack, Queen, or King"""
        return self._rank in (11, 12, 13)
    
    def is_ace(self) -> bool:
        """Returns True if card is an Ace"""
        return self._rank == 14
    
    def is_numbered(self) -> bool:
        """Returns True if card is 2-10"""
        return 2 <= self._rank <= 10
    
    def is_wild(self) -> bool:
        """Wild cards count as all suits"""
        return self._enhancement == 3
    
    def is_stone(self) -> bool:
        """Stone cards have no rank or suit"""
        return self._enhancement == 6
    
    def matches_suit(self, target_suit: int) -> bool:
        """Check if card matches suit (Wild matches all)"""
        if self.is_wild():
            return True
        if self.is_stone():
            return False  # Stone has no suit
        return self._suit == target_suit

    # --- CHIP/MULT CALCULATION METHODS ---

    def get_base_chips(self):
        """Calculates base chips based on Balatro rules."""
        if self._enhancement == 6:  # Stone Card
            return 50
        
        if self._rank == 14:  # Ace
            return 11
        elif self._rank >= 10:  # Face Cards (10, J, Q, K)
            return 10
        else:  # 2-9
            return self._rank

    def get_total_chips(self):
        """Calculates total chips (Base + Bonus + Foil)."""
        chips = self.get_base_chips()
        
        # Enhancement Bonuses
        if self._enhancement == 1:  # Bonus Card
            chips += 30
        
        # Edition Bonuses
        if self._edition == 1:  # Foil
            chips += 50
            
        return chips

    def get_total_mult(self):
        """Calculates additive Mult (+Mult)."""
        mult = 0
        if self._enhancement == 2:  # Mult Card
            mult += 4
        if self._edition == 2:  # Holographic
            mult += 10
        return mult

    def get_total_x_mult(self):
        """Calculates multiplicative Mult (xMult)."""
        x_mult = 1.0
        if self._enhancement == 4:  # Glass Card
            x_mult *= 2.0
        if self._edition == 3:  # Polychrome
            x_mult *= 1.5
        return x_mult
    
    def get_steel_mult(self) -> float:
        """Steel cards give x1.5 Mult while held in hand (not played)."""
        if self._enhancement == 5:  # Steel
            return 1.5
        return 1.0
    
    def get_gold_money(self) -> int:
        """Gold cards give $3 when held at end of round."""
        if self._enhancement == 7:  # Gold
            return 3
        return 0
    
    def get_lucky_effect(self) -> tuple:
        """
        Lucky cards: 1/5 chance for +20 Mult, 1/15 chance for +$20.
        Returns: (mult_bonus, money_bonus)
        """
        if self._enhancement != 8:  # Not Lucky
            return 0, 0
        
        mult_bonus = 20 if random.random() < 0.2 else 0  # 1/5 chance
        money_bonus = 20 if random.random() < (1/15) else 0  # 1/15 chance
        return mult_bonus, money_bonus
    
    def get_seal_effect(self) -> dict:
        """
        Returns seal effects for this card.
        - Red: Retriggers card
        - Blue: Creates Planet when held at round end
        - Gold: +$3 when played and scores
        - Purple: Creates Tarot when discarded
        """
        return {
            "retrigger": self._seal == 1,      # Red
            "spawn_planet": self._seal == 2,   # Blue
            "gold_on_score": self._seal == 3,  # Gold ($3)
            "spawn_tarot": self._seal == 4     # Purple (on discard)
        }
    
    def reset_transient_state(self):
        """
        Clears temporary flags that should not persist between rounds/blinds.
        Note: Enhancement, Edition, and Seal are PERMANENT and not cleared.
        """
        self.is_debuffed = 0

    def to_vector(self):
        """
        Converts the card into a 9-element numpy array for the Neural Network.
        Matches the 'hand_space' structure in BalatroEnv.
        
        Columns:
        0: Rank (2-14)
        1: Suit (0-3)
        2: Enhancement (0-8)
        3: Edition (0-4)
        4: Seal (0-4)
        5: Is_Debuffed (0/1)
        6: Total Chips (calculated)
        7: Total +Mult (calculated)
        8: Total xMult (calculated)
        """
        return np.array([
            self._rank,
            self._suit,
            self._enhancement,
            self._edition,
            self._seal,
            self.is_debuffed,
            self.get_total_chips(),
            self.get_total_mult(),
            self.get_total_x_mult()
        ], dtype=np.float32)

    def __repr__(self):
        r_map = {11: 'J', 12: 'Q', 13: 'K', 14: 'A'}
        s_map = {0: '♠', 1: '♥', 2: '♣', 3: '♦'}
        r_str = r_map.get(self._rank, str(self._rank))
        
        # Add modifiers to display
        mods = []
        if self._enhancement > 0:
            mods.append(ENHANCEMENT_NAMES.get(self._enhancement, "?"))
        if self._edition > 0:
            mods.append(EDITION_NAMES.get(self._edition, "?"))
        if self._seal > 0:
            mods.append(SEAL_NAMES.get(self._seal, "?") + "⚫")
        
        mod_str = f"({','.join(mods)})" if mods else ""
        return f"[{r_str}{s_map[self._suit]}{mod_str}]"
    
    def copy(self):
        """Creates a copy of this card with all properties."""
        return Card(
            self._rank, self._suit, 
            self._enhancement, self._edition, self._seal
        )


class DeckManager:
    """
    Manages the deck lifecycle: Building, Shuffling, Dealing, Discarding.
    """
    def __init__(self, deck_type="Red Deck"):
        self.deck_type = deck_type
        self.full_deck = []    # The master list of all cards
        self.draw_pile = []    # Cards waiting to be drawn
        self.hand = []         # Cards currently in hand
        self.discard_pile = [] # Cards discarded
        
        self._build_deck()

    def _build_deck(self):
        """Builds the initial 52 cards based on the deck type."""
        self.full_deck = []
        
        # Logic for different deck types
        if self.deck_type == "Abandoned Deck":
            # No Face Cards (J, Q, K) -> Only 2-10 and Ace
            valid_ranks = [r for r in RANKS if r < 11 or r == 14]
            for s in SUITS:
                for r in valid_ranks:
                    self.full_deck.append(Card(r, s))
                    
        elif self.deck_type == "Checkered Deck":
            # 26 Spades and 26 Hearts (Clubs become Spades, Diamonds become Hearts)
            for r in RANKS:
                # Original Spades (0) and Hearts (1)
                self.full_deck.append(Card(r, 0)) # Spade
                self.full_deck.append(Card(r, 1)) # Heart
                # Converted: Club -> Spade, Diamond -> Heart
                self.full_deck.append(Card(r, 0)) 
                self.full_deck.append(Card(r, 1))
        
        elif self.deck_type == "Erratic Deck":
            # Randomized Ranks and Suits
            for _ in range(52):
                r = random.choice(RANKS)
                s = random.choice(SUITS)
                self.full_deck.append(Card(r, s))
                
        else:
            # Standard 52 Card Deck (Red, Blue, Yellow, etc.)
            for s in SUITS:
                for r in RANKS:
                    self.full_deck.append(Card(r, s))
        
        # Copy full deck to draw pile initially
        self.draw_pile = self.full_deck[:]

    def shuffle(self):
        """Shuffles the draw pile."""
        random.shuffle(self.draw_pile)

    def draw_cards(self, hand_size_limit):
        """
        Fills the hand up to the hand_size_limit from the draw pile.
        Returns: The updated list of card objects in hand.
        """
        needed = hand_size_limit - len(self.hand)
        
        if needed <= 0:
            return self.hand
            
        # Draw cards
        for _ in range(needed):
            if not self.draw_pile:
                break # Deck is empty
            card = self.draw_pile.pop()
            self.hand.append(card)
            
        return self.hand

    def discard_cards(self, indices):
        """
        Moves cards at specified indices from Hand to Discard Pile.
        indices: List of integers (e.g., [0, 2])
        """
        # Sort indices in descending order to avoid shifting issues when popping
        indices = sorted(indices, reverse=True)
        
        for idx in indices:
            if 0 <= idx < len(self.hand):
                card = self.hand.pop(idx)
                self.discard_pile.append(card)

    def play_cards(self, indices):
        """
        Similar to discard, but theoretically moves them to 'Played' state.
        In Balatro, played cards also go to discard pile (usually).
        """
        # For logic purposes, played cards eventually go to discard pile
        # unless they are Glass cards that break (not implemented yet).
        self.discard_cards(indices)

    

    def reset_for_new_round(self):
        """
        Resets the deck for a new Blind/Round.
        Crucial Fix: Clears transient states (debuffs) but keeps permanent stats.
        """
        # 1. Gather all cards back
        # Note: In a real game, 'destroyed' cards would be removed from full_deck 
        # separately. Here we assume full_deck tracks the current Run state.
        
        # 2. Reset Transient Flags (The Fix)
        # Instead of deep copying (which kills permanent stats like Hiker chips),
        # we iterate and clean.
        for card in self.full_deck:
            card.reset_transient_state()
            
        # 3. Rebuild Draw Pile
        self.draw_pile = self.full_deck[:] # Shallow copy is now safe because we cleaned the objects
        self.hand = []
        self.discard_pile = []
        self.shuffle()

    def get_hand_tensor(self, max_padding):
        """
        Returns the (20, 9) numpy matrix for the Environment.
        Handles padding with zeros.
        """
        matrix = np.zeros((max_padding, 9), dtype=np.float32)
        
        for i, card in enumerate(self.hand):
            if i >= max_padding: 
                break
            matrix[i] = card.to_vector()
            
        return matrix