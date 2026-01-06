import gymnasium as gym
from gymnasium import spaces
import numpy as np
from deck_manager import DeckManager
from scoring_engine import ScoringEngine
from jokers import Joker
from shop_manager import ShopManager, Consumable, VoucherManager, calculate_dynamic_limits
from consumable_handler import consumable_handler, ConsumableContext

# Deck configurations defining starting stats and special rules for each deck type
DECK_CONFIGS = {
    "Red Deck": {
        "hands": 4, "discards": 4, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2
    },
    "Blue Deck": {
        "hands": 5, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2
    },
    "Yellow Deck": {
        "hands": 4, "discards": 3, "money": 14, "jokers": 5, "hand_size": 8, "consumables": 2
    },
    "Green Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "special_flags": ["no_interest", "money_per_hand_discard"] # No interest, earn money when hand/discard used
    },
    "Black Deck": {
        "hands": 3, "discards": 3, "money": 4, "jokers": 6, "hand_size": 8, "consumables": 2
        # +1 Joker, -1 Hand
    },
    "Magic Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "starting_vouchers": ["Crystal Ball"],
        "starting_consumables": ["The Fool", "The Fool"]
    },
    "Nebula Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 1, 
        "starting_vouchers": ["Telescope"]
        # -1 Consumable slot
    },
    "Ghost Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "starting_consumables": ["Hex"],
        "special_flags": ["spectral_in_shop"]
    },
    "Abandoned Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "deck_composition": "no_face_cards" # Only 2-10 of each suit
    },
    "Checkered Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "deck_composition": "spades_and_hearts_only" # 26 spades, 26 hearts
    },
    "Zodiac Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "starting_vouchers": ["Tarot Merchant", "Planet Merchant", "Overstock"]
    },
    "Painted Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 4, "hand_size": 10, "consumables": 2
        # +2 Hand Size, -1 Joker Slot
    },
    "Anaglyph Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "special_flags": ["double_tag_on_boss"]
    },
    "Plasma Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "scoring_mode": "balance_chips_mult", # Balance chips affect scoring
        "blind_multiplier": 2.0 # Higher blind multiplier
    },
    "Erratic Deck": {
        "hands": 4, "discards": 3, "money": 4, "jokers": 5, "hand_size": 8, "consumables": 2,
        "deck_composition": "randomized_ranks_suits" # Random ranks and suits
    }
}

# Global limits for fixed neural network input dimensions
GLOBAL_MAX_HAND_SIZE = 20
GLOBAL_MAX_JOKERS = 20
GLOBAL_MAX_CONSUMABLES = 20
GLOBAL_MAX_SELECTED_CARDS = 5
GLOBAL_MAX_SHOP_SLOTS = 10


class BalatroEnv(gym.Env):
    """
    Gymnasium environment for the Balatro card game.
    
    This environment bridges the RL agent with the game logic provided by
    DeckManager, ScoringEngine, and ShopManager. It handles state observation,
    action execution, and reward calculation.
    
    Attributes:
        deck_name: Name of the selected deck type.
        ante: Current ante level (1-8+ for endless).
        money: Player's current money.
        hands_left: Remaining hands to play this round.
        discards_left: Remaining discards this round.
    """

    # Reward bonuses for playing different hand types (encourages better hands)
    HAND_TYPE_REWARDS = {
        "High Card": 0.0,      # No bonus for worst hand
        "Pair": 0.1,           # Small bonus
        "Two Pair": 0.2,
        "Three Of A Kind": 0.3,
        "Straight": 0.4,
        "Flush": 0.4,
        "Full House": 0.5,
        "Four Of A Kind": 0.7,
        "Straight Flush": 0.9,
        "Royal Flush": 1.0,
        "Five Of A Kind": 1.0,
        "Flush House": 1.0,
        "Flush Five": 1.0,
    }

    # Base scores for Small Blind at each ante level (White Stake)
    ANTE_BASE_SCORES = {
        1: 300,
        2: 800,
        3: 2800,
        4: 6000,
        5: 11000,
        6: 20000,
        7: 35000,
        8: 50000
    }

    # Score multipliers for each blind type
    BLIND_MULTIPLIERS = {
        0: 1.0,  # Small Blind
        1: 1.5,  # Big Blind
        2: 2.0   # Boss Blind
    }

    # Money reward for clearing each blind
    BLIND_REWARDS = {
        0: 3,  # Small Blind
        1: 4,  # Big Blind
        2: 5   # Boss Blind
    }

    metadata = {'render.modes': ['human']}

    def __init__(self, deck_type="Red Deck"):
        """
        Initialize the Balatro environment.
        
        Args:
            deck_type: Name of the deck to use. Must be a key in DECK_CONFIGS.
                      Default is "Red Deck" which has balanced starting stats.
        
        Raises:
            ValueError: If deck_type is not a recognized deck name.
        """
        super(BalatroEnv, self).__init__()

        if deck_type not in DECK_CONFIGS:
            raise ValueError(f"Deck type '{deck_type}' not recognized. Available: {list(DECK_CONFIGS.keys())}")
        
        self.deck_name = deck_type
        self.current_deck_stats = DECK_CONFIGS[deck_type]
        
        # Timeout mechanism to prevent infinite loops
        self.max_steps = 1000
        self.current_step = 0
        
        print(f"Initialized BalatroEnv with deck: {self.deck_name}")
        print(f"Deck stats: {self.current_deck_stats}")
        
        # Observation space uses a dictionary to separate game components
        
        # Hand space: (20, 9) matrix for cards in hand
        # Features: rank, suit, enhancement, edition, seal, debuffed, chips, mult, x_mult
        self.hand_space = spaces.Box(
            low=0,
            high=10000,
            shape=(GLOBAL_MAX_HAND_SIZE, 9),
            dtype=np.float32
        ) 

        # Joker space: (20, 9) matrix for owned jokers
        # Features: id, edition, chips, mult, x_mult, sell_value, effect_type, effect_target
        self.joker_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(GLOBAL_MAX_JOKERS, 9), 
            dtype=np.float32
        )
        
        # Consumable space: (20, 7) matrix for tarot, planet, spectral cards
        # Features: id, type, edition, sell_value, action_type, target_id, selection_needed
        self.consumable_space = spaces.Box(
            low=0, 
            high=1000, 
            shape=(GLOBAL_MAX_CONSUMABLES, 7), 
            dtype=np.float32
        )

        # Game state vector: money, hands, discards, ante, score_ratio, slots, blind, shop_open
        self.state_space = spaces.Box(
            low=0, 
            high=np.inf, 
            shape=(10,), 
            dtype=np.float32
        )
        
        # Shop space: (10, 10) matrix for purchasable items
        self.shop_space = spaces.Box(
            low=0,
            high=10000,
            shape=(GLOBAL_MAX_SHOP_SLOTS, 10),
            dtype=np.float32
        )

        # Combine into final Observation Space
        self.observation_space = spaces.Dict({
            "hand": self.hand_space,
            "jokers": self.joker_space,
            "consumables": self.consumable_space,
            "state": self.state_space,
            "shop": self.shop_space,
            "action_mask": spaces.Box(
                low=0, high=1, shape=(150,), dtype=np.int8
            )
        })

        # Action space: 150 discrete actions
        # 0-19: select card, 20: play, 21: discard, 22-41: use consumable
        # 42-61: sell joker, 62-81: sell consumable, 82-91: buy shop item
        # 92: reroll, 93: close shop, 94: open shop, 95: next round
        TOTAL_ACTIONS = 150
        self.action_space = spaces.Discrete(TOTAL_ACTIONS)

        # Internal game state
        self.money = 0
        self.hands_left = 0
        self.discards_left = 0
        self.ante = 1
        self.current_blind_index = 0  # 0=Small, 1=Big, 2=Boss
        self.current_score = 0
        self.target_score = int(self.ANTE_BASE_SCORES[self.ante] * self.BLIND_MULTIPLIERS[self.current_blind_index])
        self.selected_indices = []  # Currently selected card indices
        
        # Game logic components
        self.deck_manager = DeckManager(deck_type)
        self.scoring_engine = ScoringEngine()

        # Joker and consumable inventories
        self.jokers = []
        self.consumables = []
        
        # Start with one basic Joker to make early ante beatable
        self.jokers.append(Joker("Joker"))
        
        # Voucher Manager (tracks owned vouchers and their effects)
        self.voucher_manager = VoucherManager()
        
        # Apply starting vouchers from deck config
        starting_vouchers = self.current_deck_stats.get("starting_vouchers", [])
        for voucher_name in starting_vouchers:
            self.voucher_manager.purchase(voucher_name)
        
        # Shop Manager (handles shop state and vectorization)
        self.shop_manager = ShopManager(self.voucher_manager)
        
        # Dynamic limits (recalculated every step)
        self.effective_limits = self._recalculate_limits()
        
    def _next_round(self):
        """
        Advance to the next blind or ante.
        
        Handles blind progression (Small -> Big -> Boss), ante advancement,
        target score calculation, and state reset for the new round.
        Also gives reward money based on the cleared blind.
        """
        # 1. Give Reward for the cleared blind
        # (Interest logic can be added here: +1$ per 5$ saved, max 5$)
        reward_money = self.BLIND_REWARDS.get(self.current_blind_index, 5)
        self.money += reward_money
        
        # 2. Advance Blind Index
        self.current_blind_index += 1
        
        # 3. Check for Ante Progression (If Boss Blind cleared)
        if self.current_blind_index > 2:
            self.current_blind_index = 0 # Reset to Small Blind
            self.ante += 1               # Go to next Ante
            
            print(f"Ante {self.ante} reached")

        # 4. Calculate New Target Score
        if self.ante <= 8:
            base_score = self.ANTE_BASE_SCORES[self.ante]
        else:
            # Endless Mode Scaling (Simplified Formula based on Ante 8)
            # Official logic is complex, this is a close approximation for RL
            # Multiplies previous base by ~1.5x - 2x exponentially
            base_score = self.ANTE_BASE_SCORES[8] * (1.5 ** (self.ante - 8))

        multiplier = self.BLIND_MULTIPLIERS[self.current_blind_index]
        self.target_score = int(base_score * multiplier)
        
        # 5. Reset Round State
        stats = self.current_deck_stats
        base_hands = stats["hands"]
        base_discards = stats["discards"]
        
        # Apply voucher bonuses for hands and discards
        if hasattr(self, 'voucher_manager'):
            base_hands += self.voucher_manager.get_hands_bonus()
            base_discards += self.voucher_manager.get_discards_bonus()
        
        self.hands_left = base_hands
        self.discards_left = base_discards
        self.current_score = 0
        self.selected_indices = []
        
        # 6. Reset Deck (Draw new hand)
        self.deck_manager.reset_for_new_round()
        self.deck_manager.draw_cards(stats["hand_size"])
        
        blind_names = ["Small Blind", "Big Blind", "Boss Blind"]
        print(f"Next round: {blind_names[self.current_blind_index]} (Ante {self.ante}), Target: {self.target_score}")

    def _recalculate_limits(self) -> dict:
        """
        Recalculate current game limits based on jokers, consumables, and vouchers.
        
        Called every step to ensure that selling items immediately removes
        their bonuses. This prevents state persistence issues.
        
        Returns:
            dict: Current limits for hand_size, joker_slots, consumable_slots.
        """
        limits = calculate_dynamic_limits(
            self.current_deck_stats,
            self.jokers,
            self.consumables
        )
        
        # Apply voucher bonuses
        if hasattr(self, 'voucher_manager'):
            limits["joker_slots"] += self.voucher_manager.get_joker_slots_bonus()
            limits["consumable_slots"] += self.voucher_manager.get_consumable_slots_bonus()
            limits["hand_size"] += self.voucher_manager.get_hand_size_bonus()
        
        # Apply permanent hand size penalties (from Ouija, Ectoplasm, etc.)
        if hasattr(self, 'hand_size_penalty'):
            limits["hand_size"] = max(1, limits["hand_size"] - self.hand_size_penalty)
        
        # Enforce global limits
        limits["joker_slots"] = max(1, min(limits["joker_slots"], 20))
        limits["consumable_slots"] = max(0, min(limits["consumable_slots"], 20))
        limits["hand_size"] = max(1, min(limits["hand_size"], 20))
        
        return limits

    def reset(self, seed=None, options=None):
        """
        Reset the environment to start a new run.
        
        Initializes all game state to starting values based on deck configuration,
        resets the deck, and draws the initial hand.
        
        Args:
            seed: Random seed for reproducibility.
            options: Additional reset options (unused).
        
        Returns:
            tuple: (observation, info_dict)
        """
        super().reset(seed=seed)
        
        # Reset step counter for timeout mechanism
        self.current_step = 0
        
        # 1. Reset Internal Stats based on Deck Config
        stats = self.current_deck_stats
        self.money = stats["money"]
        self.hands_left = stats["hands"]
        self.discards_left = stats["discards"]
        self.ante = 1
        self.current_blind_index = 0
        self.current_score = 0
        self.target_score = int(self.ANTE_BASE_SCORES[1] * self.BLIND_MULTIPLIERS[0])
        self.selected_indices = []  # Clear selected cards from previous run
        self.jokers = [Joker("Joker")]  # Start with basic Joker for easier learning
        self.consumables = []  # Clear consumables
        self.hand_size_penalty = 0  # Reset permanent penalties (Ouija, etc.)
        
        # Reset voucher manager and apply starting vouchers
        self.voucher_manager.reset()
        starting_vouchers = stats.get("starting_vouchers", [])
        for voucher_name in starting_vouchers:
            self.voucher_manager.purchase(voucher_name)
        
        # Apply voucher bonuses to starting hands/discards
        self.hands_left += self.voucher_manager.get_hands_bonus()
        self.discards_left += self.voucher_manager.get_discards_bonus()
        
        # Reset shop state with voucher manager
        self.shop_manager = ShopManager(self.voucher_manager)
        
        # Reset consumable handler state (last used tarot)
        consumable_handler.last_used_name = None
        consumable_handler.last_used_type = None
        
        # Recalculate dynamic limits
        self.effective_limits = self._recalculate_limits()
        
        # 2. Reset Deck Logic 
        self.deck_manager.reset_for_new_round()       # Gather cards, shuffle, clear debuffs
        self.deck_manager.draw_cards(stats["hand_size"]) # Draw initial hand
        
        return self._get_observation(), {}

    def step(self, action):
        """
        Execute an action and return the new state.
        
        Args:
            action: Integer action from the action space (0-149).
        
        Returns:
            tuple: (observation, reward, terminated, truncated, info)
                - observation: Current state dictionary
                - reward: Reward for this step
                - terminated: True if game ended (win or loss)
                - truncated: True if episode timed out
                - info: Additional episode information
        """
        terminated = False
        truncated = False
        info = {}
        
        self.current_step += 1
        
        # Progressive step penalty to discourage stalling (-0.01 to -0.05)
        progress_factor = min(self.current_step / 200, 1.0)
        reward = -0.01 - (0.04 * progress_factor)
        
        # Recalculate limits (ensures selling items removes bonuses immediately)
        self.effective_limits = self._recalculate_limits()
        
        # Use dynamically calculated hand size instead of base config
        hand_limit = self.effective_limits["hand_size"]
        current_hand_len = len(self.deck_manager.hand)

        # Card selection (actions 0-19)
        if 0 <= action < GLOBAL_MAX_HAND_SIZE:
            # Only allow selecting if the card actually exists in hand
            if action < current_hand_len:
                if action in self.selected_indices:
                    self.selected_indices.remove(action) # Deselect if already selected
                else:
                    # Balatro Rule: Max 5 cards can be selected at once
                    if len(self.selected_indices) < GLOBAL_MAX_SELECTED_CARDS:
                        self.selected_indices.append(action) # Add to selection
                        # No reward for selection - only step penalty applies
            else:
                reward += -0.05  # Penalty for selecting non-existent card
        
        # Play hand (action 20)
        elif action == 20:
            # Can only play if cards are selected and we have hands remaining
            if len(self.selected_indices) > 0 and self.hands_left > 0:
                
                # Validate indices are still valid (cards may have been destroyed)
                current_hand_len = len(self.deck_manager.hand)
                valid_indices = [i for i in self.selected_indices if i < current_hand_len]
                
                if len(valid_indices) == 0:
                    # All selected cards were destroyed, clear selection
                    self.selected_indices = []
                    reward += -0.05
                else:
                    self.selected_indices = valid_indices
                    
                    # Gather selected cards
                    played_cards = [self.deck_manager.hand[i] for i in self.selected_indices]

                    game_state = {
                        "discards_left": self.discards_left,
                        "hands_left": self.hands_left,
                        "money": self.money
                    }
                    
                    # 2. Calculate score using the engine (with joker bonuses!)
                    score, hand_name = self.scoring_engine.calculate_score(played_cards, self.jokers)

                    #Update score
                    self.current_score += score
                    print(f"Played: {hand_name} | Score: {score} (Jokers: {len(self.jokers)})")
                    
                    # Dense reward shaping
                    # Base reward for playing any hand
                    reward = 0.5
                    
                    # Bonus based on hand quality
                    hand_bonus = self.HAND_TYPE_REWARDS.get(hand_name, 0.0)
                    reward += hand_bonus * 2.0
                    
                    # Bonus based on score contribution
                    score_ratio = min(score / max(self.target_score, 1), 1.0)
                    reward += score_ratio * 2.0
                    
                    # Progress bonus
                    progress = min(self.current_score / max(self.target_score, 1), 1.0)
                    reward += progress * 1.0  # Up to +1.0 for full progress
                    
                    # Check for victory (beat the blind)
                    if self.current_score >= self.target_score:
                        print(f"Blind beaten: {self.current_score}/{self.target_score}")
                        reward += 10.0
                        # Agent should now choose to open shop (action 94) or skip (action 95)
                    
                    # Move played cards to discard and draw new cards
                    self.deck_manager.play_cards(self.selected_indices)
                    self.deck_manager.draw_cards(hand_limit)
                    
                    self.hands_left -= 1
                    self.selected_indices = []
                    
                    # Check for loss (out of hands without beating blind)
                    if self.hands_left == 0 and self.current_score < self.target_score:
                        terminated = True
                        # Scale penalty by how close we got (less penalty if close)
                        progress = self.current_score / max(self.target_score, 1)
                        reward += -3.0 * (1.0 - progress)  # -3 if 0%, -0 if 100%
            else:
                reward += -0.05  # Small penalty for invalid play attempt

        # Discard cards (action 21)
        elif action == 21:
            if len(self.selected_indices) > 0 and self.discards_left > 0:
                # Move discarded cards and draw replacements
                self.deck_manager.discard_cards(self.selected_indices)
                self.deck_manager.draw_cards(hand_limit)
                
                self.discards_left -= 1
                self.selected_indices = []
                reward += 0.1  # Small reward for valid discard
            else:
                reward += -0.05

        # Use consumable (actions 22-41)
        elif 22 <= action < 42:
            consumable_idx = action - 22
            
            if consumable_idx < len(self.consumables):
                consumable = self.consumables[consumable_idx]
                
                # Build context for handler
                context = ConsumableContext(
                    deck_manager=self.deck_manager,
                    scoring_engine=self.scoring_engine,
                    jokers=self.jokers,
                    consumables=self.consumables,
                    selected_indices=self.selected_indices,
                    money=self.money,
                    effective_limits=self.effective_limits
                )
                
                # Execute consumable effect
                result = consumable_handler.use_consumable(consumable, context)
                
                if result.success:
                    # Remove used consumable
                    self.consumables.pop(consumable_idx)
                    
                    # Apply money changes
                    self.money += result.money_change
                    self.money = max(0, self.money)  # Can't go negative
                    
                    # Add spawned jokers
                    for joker in result.spawned_jokers:
                        if len(self.jokers) < self.effective_limits["joker_slots"]:
                            self.jokers.append(joker)
                    
                    # Add spawned consumables
                    for cons in result.spawned_consumables:
                        if len(self.consumables) < self.effective_limits["consumable_slots"]:
                            self.consumables.append(cons)
                    
                    # Handle special hand size penalties (Ouija, Ectoplasm)
                    if "hand size -1" in result.message.lower():
                        # This is tracked via a permanent modifier
                        # For simplicity, we'll add a penalty attribute
                        if not hasattr(self, 'hand_size_penalty'):
                            self.hand_size_penalty = 0
                        self.hand_size_penalty += 1
                    
                    print(f"Consumable: {result}")
                    reward = 0.1  # Small reward for successful use
                else:
                    print(f"Consumable Failed: {result}")
                    reward = -0.05  # Small penalty for failed attempt
            else:
                reward = -0.1  # Penalty for invalid consumable index

        # Sell joker (actions 42-61)
        elif 42 <= action < 62:
            joker_idx = action - 42
            
            if joker_idx < len(self.jokers):
                joker = self.jokers.pop(joker_idx)
                self.money += joker.sell_value
                print(f"Sold {joker.name} for ${joker.sell_value}")
                reward += -0.2  # PENALTY for selling jokers (they're valuable!)
            else:
                reward += -0.05  # Penalty for invalid index

        # Sell consumable (actions 62-81)
        elif 62 <= action < 82:
            consumable_idx = action - 62
            
            if consumable_idx < len(self.consumables):
                consumable = self.consumables.pop(consumable_idx)
                self.money += consumable.sell_value
                print(f"Sold {consumable.name} for ${consumable.sell_value}")
                reward += 0.0  # Neutral - consumables can be sold
            else:
                reward += -0.05

        # Buy shop item (actions 82-91)
        elif 82 <= action < 92:
            shop_slot = action - 82
            
            if not self.shop_manager.is_open:
                reward = -0.1  # Shop not open
            else:
                # Attempt purchase
                item, new_money = self.shop_manager.purchase_item(shop_slot, self.money)
                
                if item is not None:
                    self.money = new_money
                    
                    # Add item to appropriate inventory
                    if isinstance(item, Joker):
                        if len(self.jokers) < self.effective_limits["joker_slots"]:
                            self.jokers.append(item)
                            print(f"Bought Joker: {item.name} for ${item.cost}")
                            
                            # Reward based on joker stats
                            joker_value = (
                                item.base_mult * 0.5 +
                                item.base_chips * 0.02 +
                                (item.base_x_mult - 1.0) * 5.0
                            )
                            reward = max(1.0, joker_value)
                            print(f"  Joker reward: +{reward:.1f}")
                        else:
                            # Refund - no joker slots
                            self.money += item.cost
                            print(f"No joker slots available!")
                            reward = -0.1
                    elif isinstance(item, Consumable):
                        if len(self.consumables) < self.effective_limits["consumable_slots"]:
                            self.consumables.append(item)
                            print(f"Bought Consumable: {item.name} for ${item.cost}")
                            reward = 0.15
                        else:
                            # Refund - no consumable slots
                            self.money += item.cost
                            print(f"No consumable slots available!")
                            reward = -0.1
                else:
                    reward = -0.05  # Failed to buy (not enough money or item sold)

        # Reroll shop (action 92)
        elif action == 92:
            if not self.shop_manager.is_open:
                reward = -0.1
            else:
                success, new_money = self.shop_manager.reroll(self.money)
                if success:
                    self.money = new_money
                    print(f"Rerolled shop for ${self.shop_manager.reroll_cost - 1}")
                    reward = 0.0  # Neutral - reroll is a gamble
                else:
                    print(f"Can't afford reroll (${self.shop_manager.reroll_cost})")
                    reward = -0.05

        # Close/skip shop (action 93)
        elif action == 93:
            if self.shop_manager.is_open:
                self.shop_manager.close_shop()
                print("Skipped shop, moving to next blind...")
                # Advance to next round after skipping shop
                self._next_round()
                reward = 0.0
            else:
                reward = -0.1  # Shop already closed

        # Open shop (action 94)
        elif action == 94:
            if not self.shop_manager.is_open and self.current_score >= self.target_score:
                self.shop_manager.open_shop()
                print(f"Shop opened! Reroll cost: ${self.shop_manager.reroll_cost}")
                print(f"Available items: {[item.name for item in self.shop_manager.get_available_items()]}")
                reward = 0.5  # Encourage opening shop to buy jokers!
            else:
                reward = -0.1  # Can't open shop

        # Next round / skip shop (action 95)
        elif action == 95:
            if self.current_score >= self.target_score:
                # Penalty for skipping shop with money available
                if self.money >= 4 and not self.shop_manager.is_open:
                    reward = -5.0
                    print(f"Penalty: Skipped shop with ${self.money}")
                elif self.shop_manager.is_open and self.money >= 4:
                    reward = -3.0
                    print(f"Penalty: Left shop with ${self.money} unspent")
                else:
                    reward = 0.0  # OK - no money to spend
                
                if self.shop_manager.is_open:
                    self.shop_manager.close_shop()
                self._next_round()
                print("Proceeding to next blind...")
            else:
                reward = -0.1  # Haven't beaten current blind yet

        # Buy voucher (action 96)
        elif action == 96:
            if not self.shop_manager.is_open:
                reward = -0.1  # Shop not open
            elif self.shop_manager.shop_voucher is None:
                reward = -0.05  # No voucher available
            else:
                success, new_money = self.shop_manager.purchase_voucher(self.money)
                if success:
                    self.money = new_money
                    # Recalculate limits since voucher may affect slots
                    self.effective_limits = self._recalculate_limits()
                    print(f"Bought voucher! Now have {len(self.voucher_manager.owned_vouchers)} vouchers")
                    reward = 2.0  # Vouchers are very valuable
                else:
                    reward = -0.05  # Can't afford voucher

        # Timeout check (harsh penalty to prevent infinite loops)
        if self.current_step >= self.max_steps:
            truncated = True
            reward += -20.0
        
        # Episode end info for logging
        if terminated or truncated:
            info = {
                "ante": self.ante,
                "score": self.current_score,
                "target": self.target_score,
                "money": self.money,
                "jokers": len(self.jokers),
                "episode_length": self.current_step,
                "win": self.ante > 8,
                "timeout": self.current_step >= self.max_steps,
                "blind": self.current_blind_index
            }
        
        obs = self._get_observation()
        
        return obs, reward, terminated, truncated, info

    def _get_observation(self):
        """
        Build the observation dictionary from current game state.
        
        Returns:
            dict: Observation containing hand, jokers, consumables, state,
                  shop, and action_mask arrays.
        """
        # 1. Get real hand tensor from DeckManager
        hand_obs = self.deck_manager.get_hand_tensor(GLOBAL_MAX_HAND_SIZE)

        # 2. Build Joker observation matrix
        joker_obs = np.zeros((GLOBAL_MAX_JOKERS, 9), dtype=np.float32)
        for i, joker in enumerate(self.jokers):
            if i >= GLOBAL_MAX_JOKERS:
                break
            joker_obs[i] = joker.to_vector()

        # 3. Build Consumable observation matrix  
        consumable_obs = np.zeros((GLOBAL_MAX_CONSUMABLES, 7), dtype=np.float32)
        for i, consumable in enumerate(self.consumables):
            if i >= GLOBAL_MAX_CONSUMABLES:
                break
            consumable_obs[i] = consumable.to_vector()

        # 4. Calculate score progress ratio
        score_ratio = 0.0
        if self.target_score > 0:
            score_ratio = self.current_score / self.target_score

        # 5. Build State Vector (expanded to 10 elements)
        # Includes dynamic limits so agent can see current capacity
        state_obs = np.array([
            float(self.money),
            float(self.hands_left),
            float(self.discards_left),
            float(self.ante),
            float(score_ratio),
            float(self.effective_limits["joker_slots"]),
            float(self.effective_limits["consumable_slots"]),
            float(self.effective_limits["hand_size"]),
            float(self.current_blind_index),
            float(1.0 if self.shop_manager.is_open else 0.0)
        ], dtype=np.float32)

        # 6. Get shop observation (vectorized shop items)
        shop_obs = self.shop_manager.get_shop_vector(GLOBAL_MAX_SHOP_SLOTS)

        # 7. Get action mask for valid actions
        action_mask = self._get_action_mask()

        return {
            "hand": hand_obs,
            "jokers": joker_obs,
            "consumables": consumable_obs,
            "state": state_obs,
            "shop": shop_obs,
            "action_mask": action_mask
        }
    
    def _get_action_mask(self) -> np.ndarray:
        """
        Generate binary mask indicating valid actions.
        
        The mask prevents the agent from selecting invalid actions during
        training and evaluation. Actions are enabled based on game state.
        
        Returns:
            np.ndarray: Shape (150,) with 1 for valid actions, 0 for invalid.
        """
        mask = np.zeros(150, dtype=np.int8)
        
        current_hand_len = len(self.deck_manager.hand)
        shop_open = self.shop_manager.is_open
        blind_beaten = self.current_score >= self.target_score
        
        # Gameplay phase (shop closed, blind not beaten)
        if not shop_open and not blind_beaten:
            # Card selection (0-19): Only for cards in hand
            for i in range(min(current_hand_len, GLOBAL_MAX_HAND_SIZE)):
                mask[i] = 1
            
            # Play (20): Valid if cards selected and hands left
            if len(self.selected_indices) > 0 and self.hands_left > 0:
                mask[20] = 1
            
            # Discard (21): Valid if cards selected and discards left
            if len(self.selected_indices) > 0 and self.discards_left > 0:
                mask[21] = 1
            
            # Use consumable (22-41): Valid for owned consumables
            for i, consumable in enumerate(self.consumables):
                if i < 20:
                    mask[22 + i] = 1
        
        # Blind beaten - can open shop or skip
        if blind_beaten and not shop_open:
            mask[94] = 1  # Open shop
            if self.money < 2:
                mask[95] = 1  # Skip to next round only if no money
        
        # Shop phase
        if shop_open:
            # Buy shop items (82-91)
            shop_items = self.shop_manager.shop_items
            affordable_items = 0
            for i, item in enumerate(shop_items):
                if item is not None and i < 10:
                    # ShopItem uses 'cost' not 'price', apply discount
                    item_cost = self.shop_manager.get_discounted_cost(
                        item.cost if hasattr(item, 'cost') else 999
                    )
                    if item_cost <= self.money and not item.is_sold:
                        mask[82 + i] = 1
                        affordable_items += 1
            
            # Buy voucher (96): Valid if voucher available and affordable
            if self.shop_manager.shop_voucher is not None:
                voucher_cost = self.shop_manager.get_discounted_cost(
                    self.shop_manager.shop_voucher.cost
                )
                if voucher_cost <= self.money:
                    mask[96] = 1
                    affordable_items += 1
            
            # Reroll (92): Valid if enough money
            if self.money >= self.shop_manager.reroll_cost:
                mask[92] = 1
            
            # Close shop (93) - only if no affordable items or broke
            if affordable_items == 0 or self.money < 2:
                mask[93] = 1
        
        # Selling allowed in shop or after beating blind
        if shop_open or blind_beaten:
            # Sell joker (42-61)
            for i in range(len(self.jokers)):
                if i < 20:
                    mask[42 + i] = 1
            
            # Sell consumable (62-81)
            for i in range(len(self.consumables)):
                if i < 20:
                    mask[62 + i] = 1
        
        # Ensure at least one action is valid (fallback)
        if mask.sum() == 0:
            # If nothing valid, allow card selection if hand exists
            if current_hand_len > 0:
                mask[0] = 1
            else:
                mask[20] = 1  # Force play attempt
        
        return mask
    
    def action_masks(self) -> np.ndarray:
        """
        Return the current valid action mask for MaskablePPO.
        
        This method is required by sb3-contrib's MaskablePPO wrapper.
        
        Returns:
            np.ndarray: Binary mask where 1 indicates valid actions.
        """
        return self._get_action_mask()