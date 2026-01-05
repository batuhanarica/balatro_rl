"""
Balatro RL - Heuristic Agent Simulation

This module provides a heuristic-based agent that plays Balatro using
simple rule-based decision making. Useful for testing environment logic
and comparing against RL agent performance.

Basic Strategy:
    1. Card Selection: Prefer combinations like Pair, Three of a Kind, Flush
    2. Play Hand: If cards are selected and hands remaining, play them
    3. Shop: If open and have money, buy items; otherwise exit
    4. Discard: If hand is weak and discards available, cycle cards

Action Space Reference:
    0-19:  Select/Deselect card
    20:    Play hand
    21:    Discard selected cards
    22-41: Use consumable
    42-61: Sell joker
    62-81: Sell consumable
    82-91: Buy from shop (slot 0-9)
    92:    Reroll
    93:    Close/Skip shop
    94:    Open shop
    95:    Go to next round
"""

import random
import time
from collections import Counter
from balatro_env import BalatroEnv

# Configuration
MAX_STEPS = 5000        # Maximum steps per simulation
VERBOSE = True          # Enable detailed output
SLEEP_DELAY = 0.0       # Delay between steps for debugging


class HeuristicAgent:
    """
    Agent that makes decisions using rule-based heuristics.
    
    Unlike random agents, this follows basic poker strategy to find
    good card combinations and manages shop interactions logically.
    
    Attributes:
        env: Reference to the BalatroEnv instance.
        phase: Current game phase (play, shop, transition).
    """
    
    def __init__(self, env: BalatroEnv):
        """
        Initialize the heuristic agent.
        
        Args:
            env: The BalatroEnv instance to play in.
        """
        self.env = env
        self.phase = "play"
    
    def get_action(self, obs) -> int:
        """
        Determine the best action based on current game state.
        
        Args:
            obs: Current observation dictionary from the environment.
        
        Returns:
            int: Action to execute (0-95).
        """
        state = obs['state']
        money = int(state[0])
        hands_left = int(state[1])
        discards_left = int(state[2])
        shop_open = int(state[9])
        
        # --- PHASE DETECTION ---
        if shop_open == 1:
            return self._shop_action(obs, money)
        
        # Did we beat the blind?
        if self.env.current_score >= self.env.target_score:
            return self._post_blind_action()
        
        # Normal gameplay
        return self._play_action(obs, hands_left, discards_left)
    
    def _play_action(self, obs, hands_left: int, discards_left: int) -> int:
        """
        Handle normal gameplay: select cards, play, or discard.
        
        Strategy:
            1. Find the best card combination in hand
            2. If hand quality is low and discards available, discard weak cards
            3. If good hand is selected, play it
        
        Args:
            obs: Current observation dictionary.
            hands_left: Remaining hands this round.
            discards_left: Remaining discards this round.
        
        Returns:
            int: Action to execute.
        """
        hand = self.env.deck_manager.hand
        selected = self.env.selected_indices
        
        # En iyi kombinasyonu bul
        best_indices = self._find_best_combination(hand)
        best_cards = [hand[i] for i in best_indices] if best_indices else []
        hand_quality = self._evaluate_hand_quality(best_cards)
        
        # --- DISCARD LOGIC ---
        # If hand quality is low and discard available, perform discard
        if hand_quality <= 2 and discards_left > 0 and hands_left > 1:
            # Discard cards not in the combination (max 5)
            cards_to_discard = [i for i in range(len(hand)) if i not in best_indices][:5]
            
            if cards_to_discard:
                # First clear the selection
                if selected and selected != cards_to_discard:
                    # Need to select different cards from current selection
                    for idx in list(selected):
                        if idx not in cards_to_discard:
                            return idx  # Deselect this card
                
                # Select cards to discard
                for idx in cards_to_discard:
                    if idx not in selected:
                        return idx  # Select this card for discard
                
                # All cards selected, perform discard
                if set(selected) == set(cards_to_discard):
                    return 21  # Discard
        
        # --- SELECTION LOGIC ---
        # Select the best combination
        if not selected:
            if best_indices:
                return best_indices[0]
        
        # Cards selected but haven't completed best combination
        if len(selected) < len(best_indices):
            for idx in best_indices:
                if idx not in selected:
                    return idx
        
        # Wrong cards selected, fix it
        if selected and set(selected) != set(best_indices[:len(selected)]):
            # Remove selected card not in combination
            for idx in selected:
                if idx not in best_indices:
                    return idx  # Deselect
        
        # --- PLAY LOGIC ---
        if len(selected) >= 2 and hands_left > 0:
            return 20  # Play
        
        # Fallback
        if len(hand) > 0 and not selected:
            return random.randint(0, len(hand) - 1)
        
        if selected and hands_left > 0:
            return 20
        
        return 20
    
    def _shop_action(self, obs, money: int) -> int:
        """
        Handle shop phase: buy items, reroll, or exit.
        
        Args:
            obs: Current observation dictionary.
            money: Current money available.
        
        Returns:
            int: Shop action to execute.
        """
        shop_items = self.env.shop_manager.get_available_items()
        
        # 1. If there's something affordable -> Buy it
        affordable_slots = []
        for i, item in enumerate(shop_items):
            if item is not None and item.cost <= money:
                affordable_slots.append(i)
        
        if affordable_slots:
            # Prefer Jokers (usually more powerful)
            for slot in affordable_slots:
                item = shop_items[slot]
                if hasattr(item, 'effect_type'):  # Joker
                    return 82 + slot  # Buy
            
            # Otherwise buy random item
            slot = random.choice(affordable_slots)
            return 82 + slot  # Buy
        
        # 2. If can afford reroll (20% chance)
        reroll_cost = self.env.shop_manager.reroll_cost
        if money >= reroll_cost and random.random() < 0.2:
            return 92  # Reroll
        
        # 3. Exit shop
        return 93  # Skip/Close shop
    
    def _post_blind_action(self) -> int:
        """
        Handle transition after beating a blind.
        
        Returns:
            int: Either open shop (94) or next round (95).
        """
        # 70% chance to enter shop
        if random.random() < 0.7:
            return 94  # Open shop
        else:
            return 95  # Next round (skip shop)
    
    def _find_best_combination(self, hand) -> list:
        """
        Find the best poker combination from cards in hand.
        
        Searches for combinations in order of strength:
        Four of a Kind > Three of a Kind > Flush > Pair > Straight > High Card
        
        Args:
            hand: List of Card objects in the current hand.
        
        Returns:
            list: Indices of cards forming the best combination.
        """
        if not hand:
            return []
        
        # Rank sayımı
        rank_counts = Counter(card.rank for card in hand)
        # Suit sayımı  
        suit_counts = Counter(card.suit for card in hand)
        
        # 1. Look for Four of a Kind
        for rank, count in rank_counts.items():
            if count >= 4:
                return [i for i, c in enumerate(hand) if c.rank == rank][:4]
        
        # 2. Look for Three of a Kind
        for rank, count in rank_counts.items():
            if count >= 3:
                return [i for i, c in enumerate(hand) if c.rank == rank][:3]
        
        # 3. Look for Flush (5 same suit)
        for suit, count in suit_counts.items():
            if count >= 5:
                return [i for i, c in enumerate(hand) if c.suit == suit][:5]
        
        # 4. Look for Pair
        for rank, count in rank_counts.items():
            if count >= 2:
                return [i for i, c in enumerate(hand) if c.rank == rank][:2]
        
        # 5. Look for Straight (simplified)
        sorted_indices = sorted(range(len(hand)), key=lambda i: hand[i].rank)
        ranks = [hand[i].rank for i in sorted_indices]
        
        # Check for 5 consecutive cards
        for start in range(len(ranks) - 4):
            if ranks[start + 4] - ranks[start] == 4:
                return sorted_indices[start:start + 5]
        
        # 6. Select highest cards (high card)
        sorted_by_rank = sorted(range(len(hand)), key=lambda i: hand[i].rank, reverse=True)
        return sorted_by_rank[:1]  # Highest single card
    
    def _is_good_hand(self, cards) -> bool:
        """
        Check if selected cards form a worthwhile hand.
        
        Args:
            cards: List of Card objects to evaluate.
        
        Returns:
            bool: True if hand quality is 2 or better (at least a Pair).
        """
        return self._evaluate_hand_quality(cards) >= 2
    
    def _evaluate_hand_quality(self, cards) -> int:
        """
        Rate hand quality on a scale of 0-6.
        
        Quality levels:
            0: No cards
            1: High Card
            2: Pair
            3: Two Pair or Three of a Kind
            4: Straight or Flush
            5: Full House or Four of a Kind
        
        Args:
            cards: List of Card objects to evaluate.
        
        Returns:
            int: Quality score from 0 to 5.
        """
        if len(cards) < 1:
            return 0
        
        ranks = [c.rank for c in cards]
        suits = [c.suit for c in cards]
        
        rank_counts = Counter(ranks)
        suit_counts = Counter(suits)
        
        max_rank_count = max(rank_counts.values()) if rank_counts else 0
        max_suit_count = max(suit_counts.values()) if suit_counts else 0
        num_pairs = sum(1 for count in rank_counts.values() if count >= 2)
        
        # Four of a Kind
        if max_rank_count >= 4:
            return 5
        
        # Full House (3 + 2)
        if max_rank_count >= 3 and num_pairs >= 2:
            return 5
        
        # Flush (5 same suit)
        if max_suit_count >= 5:
            return 4
        
        # Straight check
        sorted_ranks = sorted(set(ranks))
        if len(sorted_ranks) >= 5:
            for i in range(len(sorted_ranks) - 4):
                if sorted_ranks[i+4] - sorted_ranks[i] == 4:
                    return 4
        
        # Three of a Kind
        if max_rank_count >= 3:
            return 3
        
        # Two Pair
        if num_pairs >= 2:
            return 3
        
        # Pair
        if max_rank_count >= 2:
            return 2
        
        # High Card
        return 1


def print_state(env, step: int, action: int):
    """
    Display the current game state.
    
    Args:
        env: The BalatroEnv instance.
        step: Current step number.
        action: Action that was just taken.
    """
    action_names = {
        20: "PLAY HAND",
        21: "DISCARD",
        92: "REROLL SHOP",
        93: "SKIP SHOP",
        94: "OPEN SHOP",
        95: "NEXT ROUND"
    }
    
    if 0 <= action < 20:
        action_name = f"SELECT CARD {action}"
    elif 22 <= action < 42:
        action_name = f"USE CONSUMABLE {action - 22}"
    elif 42 <= action < 62:
        action_name = f"SELL JOKER {action - 42}"
    elif 62 <= action < 82:
        action_name = f"SELL CONSUMABLE {action - 62}"
    elif 82 <= action < 92:
        action_name = f"BUY SLOT {action - 82}"
    else:
        action_name = action_names.get(action, f"ACTION {action}")
    
    blind_names = ["Small", "Big", "Boss"]
    blind_name = blind_names[env.current_blind_index]
    
    print(f"\n[Step {step}] Action: {action_name}")
    print(f"  Money: ${env.money} | Hands: {env.hands_left} | Discards: {env.discards_left}")
    print(f"  Score: {env.current_score}/{env.target_score} ({blind_name} Blind, Ante {env.ante})")
    print(f"  Jokers: {len(env.jokers)} | Consumables: {len(env.consumables)}")
    print(f"  Selected: {env.selected_indices}")


def simulate_run(deck_type: str = "Red Deck", max_steps: int = MAX_STEPS):
    """
    Run a single game simulation with the heuristic agent.
    
    Args:
        deck_type: Name of the deck to use.
        max_steps: Maximum steps before stopping.
    
    Returns:
        dict: Results including steps, ante, money, reward, and win status.
    """
    print("=" * 60)
    print(f"BALATRO RL - Heuristic Agent Simulation")
    print(f"Deck: {deck_type}")
    print("=" * 60)
    
    # Create environment
    env = BalatroEnv(deck_type=deck_type)
    obs, _ = env.reset()
    
    # Create agent
    agent = HeuristicAgent(env)
    
    # Simulation variables
    total_reward = 0
    step = 0
    terminated = False
    
    # Main loop
    while not terminated and step < max_steps:
        # Agent determines action
        action = agent.get_action(obs)
        
        # Execute action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        # Print state (optional)
        if VERBOSE and (action in [20, 21, 93, 94, 95] or 82 <= action < 92):
            print_state(env, step, action)
        
        # Check for game end
        if env.ante > 8:
            print("\n" + "=" * 60)
            print("VICTORY - Completed all 8 Antes")
            print("=" * 60)
            break
        
        # Debug delay
        if SLEEP_DELAY > 0:
            time.sleep(SLEEP_DELAY)
    
    # Results
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"  Total Steps:   {step}")
    print(f"  Final Ante:    {env.ante}")
    print(f"  Final Blind:   {['Small', 'Big', 'Boss'][env.current_blind_index]}")
    print(f"  Final Money:   ${env.money}")
    print(f"  Total Reward:  {total_reward:.2f}")
    print(f"  Jokers Owned:  {[j.name for j in env.jokers]}")
    print(f"  Result:        {'LOST' if terminated else 'TIMEOUT' if step >= max_steps else 'WON'}")
    
    return {
        "steps": step,
        "ante": env.ante,
        "money": env.money,
        "reward": total_reward,
        "won": env.ante > 8
    }


def run_multiple_simulations(n_runs: int = 10, deck_type: str = "Red Deck"):
    """
    Run multiple simulations and report aggregate statistics.
    
    Args:
        n_runs: Number of simulations to run.
        deck_type: Name of the deck to use.
    
    Returns:
        list: List of result dictionaries from each simulation.
    """
    global VERBOSE
    VERBOSE = False  # Silent mode for multiple runs
    
    print(f"\nRunning {n_runs} simulations with {deck_type}...")
    print("-" * 40)
    
    results = []
    for i in range(n_runs):
        print(f"  Run {i+1}/{n_runs}...", end=" ")
        result = simulate_run(deck_type, max_steps=2000)
        results.append(result)
        print(f"Ante {result['ante']}, {'WON' if result['won'] else 'LOST'}")
    
    # Statistics
    avg_ante = sum(r['ante'] for r in results) / n_runs
    avg_reward = sum(r['reward'] for r in results) / n_runs
    win_rate = sum(1 for r in results if r['won']) / n_runs * 100
    max_ante = max(r['ante'] for r in results)
    
    print("\n" + "=" * 40)
    print("AGGREGATE STATISTICS")
    print("=" * 40)
    print(f"  Win Rate:      {win_rate:.1f}%")
    print(f"  Avg Ante:      {avg_ante:.2f}")
    print(f"  Max Ante:      {max_ante}")
    print(f"  Avg Reward:    {avg_reward:.2f}")
    
    VERBOSE = True
    return results


# --- MAIN ---
if __name__ == "__main__":
    # Single simulation
    simulate_run("Red Deck")
    
    # Multiple simulations (uncomment to activate)
    # run_multiple_simulations(n_runs=10, deck_type="Red Deck")
