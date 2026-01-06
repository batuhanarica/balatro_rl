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
# All 150 jokers from Balatro with their properties
# Rarity: 1=Common (61), 2=Uncommon (64), 3=Rare (20), 4=Legendary (5)
JOKER_DEFINITIONS = {
    "Joker": {"id": 1, "rarity": 1, "cost": 2, "chips": 0, "mult": 4, "x_mult": 1.0, "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL, "desc": "+4 Mult"},
    "Greedy Joker": {"id": 2, "rarity": 1, "cost": 5, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 3, "desc": "+3 Mult per Diamond"},
    "Lusty Joker": {"id": 3, "rarity": 1, "cost": 5, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 1, "desc": "+3 Mult per Heart"},
    "Wrathful Joker": {"id": 4, "rarity": 1, "cost": 5, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 2, "desc": "+3 Mult per Spade"},
    "Gluttonous Joker": {"id": 5, "rarity": 1, "cost": 5, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 0, "desc": "+3 Mult per Club"},
    "Jolly Joker": {"id": 6, "rarity": 1, "cost": 3, "chips": 0, "mult": 8, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "PAIR", "desc": "+8 Mult if Pair"},
    "Zany Joker": {"id": 7, "rarity": 1, "cost": 4, "chips": 0, "mult": 12, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "THREE_OF_A_KIND", "desc": "+12 Mult if Three of a Kind"},
    "Mad Joker": {"id": 8, "rarity": 1, "cost": 4, "chips": 0, "mult": 10, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "TWO_PAIR", "desc": "+10 Mult if Two Pair"},
    "Crazy Joker": {"id": 9, "rarity": 1, "cost": 4, "chips": 0, "mult": 12, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "STRAIGHT", "desc": "+12 Mult if Straight"},
    "Droll Joker": {"id": 10, "rarity": 1, "cost": 4, "chips": 0, "mult": 10, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "FLUSH", "desc": "+10 Mult if Flush"},
    "Sly Joker": {"id": 11, "rarity": 1, "cost": 3, "chips": 50, "mult": 0, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "PAIR", "desc": "+50 Chips if Pair"},
    "Wily Joker": {"id": 12, "rarity": 1, "cost": 4, "chips": 100, "mult": 0, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "THREE_OF_A_KIND", "desc": "+100 Chips if Three of a Kind"},
    "Clever Joker": {"id": 13, "rarity": 1, "cost": 4, "chips": 80, "mult": 0, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "TWO_PAIR", "desc": "+80 Chips if Two Pair"},
    "Devious Joker": {"id": 14, "rarity": 1, "cost": 4, "chips": 100, "mult": 0, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "STRAIGHT", "desc": "+100 Chips if Straight"},
    "Crafty Joker": {"id": 15, "rarity": 1, "cost": 4, "chips": 80, "mult": 0, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "FLUSH", "desc": "+80 Chips if Flush"},
    "Half Joker": {"id": 16, "rarity": 1, "cost": 5, "chips": 0, "mult": 20, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+20 Mult if 3 or fewer cards"},
    "Joker Stencil": {"id": 17, "rarity": 2, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X1 Mult per empty Joker slot"},
    "Four Fingers": {"id": 18, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Flush/Straight need 4 cards"},
    "Mime": {"id": 19, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger all held card abilities"},
    "Credit Card": {"id": 20, "rarity": 1, "cost": 1, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "Go to -$20 debt"},
    "Ceremonial Dagger": {"id": 21, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "Destroy right Joker, +2x sell value Mult"},
    "Banner": {"id": 22, "rarity": 1, "cost": 5, "chips": 30, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+30 Chips per discard"},
    "Mystic Summit": {"id": 23, "rarity": 1, "cost": 5, "chips": 0, "mult": 15, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+15 Mult if 0 discards"},
    "Marble Joker": {"id": 24, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Add Stone card when blind selected"},
    "Loyalty Card": {"id": 25, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 4.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X4 Mult every 6 hands"},
    "8 Ball": {"id": 26, "rarity": 1, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 in 4 chance for 8s to create Tarot"},
    "Misprint": {"id": 27, "rarity": 1, "cost": 4, "chips": 0, "mult": 12, "x_mult": 1.0, "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL, "desc": "+0-23 Mult random"},
    "Dusk": {"id": 28, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger all cards in final hand"},
    "Raised Fist": {"id": 29, "rarity": 1, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+Mult x2 per lowest rank"},
    "Chaos the Clown": {"id": 30, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 free shop reroll"},
    "Fibonacci": {"id": 31, "rarity": 2, "cost": 8, "chips": 0, "mult": 8, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+8 Mult for Ace/2/3/5/8"},
    "Steel Joker": {"id": 32, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.2, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X0.2 Mult per Steel card"},
    "Scary Face": {"id": 33, "rarity": 1, "cost": 4, "chips": 30, "mult": 0, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+30 Chips for face cards"},
    "Abstract Joker": {"id": 34, "rarity": 1, "cost": 4, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+3 Mult per Joker"},
    "Delayed Gratification": {"id": 35, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$2 per discard if none used"},
    "Hack": {"id": 36, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger 2/3/4/5"},
    "Pareidolia": {"id": 37, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "All cards are face cards"},
    "Gros Michel": {"id": 38, "rarity": 1, "cost": 5, "chips": 0, "mult": 15, "x_mult": 1.0, "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL, "perishable": True, "desc": "+15 Mult, 1 in 6 die"},
    "Even Steven": {"id": 39, "rarity": 1, "cost": 4, "chips": 0, "mult": 4, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+4 Mult for even ranks"},
    "Odd Todd": {"id": 40, "rarity": 1, "cost": 4, "chips": 31, "mult": 0, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+31 Chips for odd ranks"},
    "Scholar": {"id": 41, "rarity": 1, "cost": 4, "chips": 20, "mult": 4, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+20 Chips/+4 Mult for Aces"},
    "Business Card": {"id": 42, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "1 in 2 chance face cards give $2"},
    "Supernova": {"id": 43, "rarity": 1, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+Mult x hand times played"},
    "Ride the Bus": {"id": 44, "rarity": 1, "cost": 6, "chips": 0, "mult": 1, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 1, "desc": "+1 Mult per hand without face"},
    "Space Joker": {"id": 45, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 in 4 upgrade poker hand"},
    "Egg": {"id": 46, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "+$3 sell value end of round"},
    "Burglar": {"id": 47, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+3 Hands, lose discards"},
    "Blackboard": {"id": 48, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X3 if all Spades/Clubs"},
    "Runner": {"id": 49, "rarity": 1, "cost": 5, "chips": 15, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 15, "desc": "+15 Chips if Straight"},
    "Ice Cream": {"id": 50, "rarity": 1, "cost": 5, "chips": 100, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+100 Chips, -5 per hand"},
    "DNA": {"id": 51, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 card hand copies card"},
    "Splash": {"id": 52, "rarity": 1, "cost": 3, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "All cards count in scoring"},
    "Blue Joker": {"id": 53, "rarity": 1, "cost": 5, "chips": 2, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 2, "desc": "+2 Chips per card in deck"},
    "Sixth Sense": {"id": 54, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "6 creates Spectral card"},
    "Constellation": {"id": 55, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.1, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.1, "desc": "X0.1 Mult per Planet"},
    "Hiker": {"id": 56, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Cards +5 Chips"},
    "Faceless Joker": {"id": 57, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$5 if 3+ face discarded"},
    "Green Joker": {"id": 58, "rarity": 1, "cost": 4, "chips": 0, "mult": 1, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+1 Mult per hand, -1 per discard"},
    "Superposition": {"id": 59, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Ace+Straight creates Tarot"},
    "To Do List": {"id": 60, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$4 if hand type match"},
    "Cavendish": {"id": 61, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.PASSIVE, "target": EffectTarget.GLOBAL, "perishable": True, "desc": "X3 Mult, 1 in 1000 die"},
    "Card Sharp": {"id": 62, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X3 if hand played twice"},
    "Red Card": {"id": 63, "rarity": 1, "cost": 5, "chips": 0, "mult": 3, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+3 Mult per pack skipped"},
    "Madness": {"id": 64, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X0.5 Mult, destroy Joker"},
    "Square Joker": {"id": 65, "rarity": 1, "cost": 4, "chips": 4, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+4 Chips if 4 cards"},
    "Séance": {"id": 66, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Straight Flush creates Spectral"},
    "Riff-Raff": {"id": 67, "rarity": 1, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Create 2 Common Jokers"},
    "Vampire": {"id": 68, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.1, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.1, "desc": "X0.1 per Enhanced card"},
    "Shortcut": {"id": 69, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Straights with gaps"},
    "Hologram": {"id": 70, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.25, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.25, "desc": "X0.25 per card added"},
    "Vagabond": {"id": 71, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Tarot if hand <= $4"},
    "Baron": {"id": 72, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X1.5 per King"},
    "Cloud 9": {"id": 73, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$1 per 9 in deck"},
    "Rocket": {"id": 74, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$1/round, +$2 per boss"},
    "Obelisk": {"id": 75, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.2, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.2, "desc": "X0.2 per hand without main"},
    "Midas Mask": {"id": 76, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Face cards become Gold"},
    "Luchador": {"id": 77, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Sell to disable boss"},
    "Photograph": {"id": 78, "rarity": 1, "cost": 5, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "First face X2 Mult"},
    "Gift Card": {"id": 79, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "+$1 all cards end round"},
    "Turtle Bean": {"id": 80, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+5 hand size, -1/round"},
    "Erosion": {"id": 81, "rarity": 2, "cost": 6, "chips": 4, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+4 Chips per card below deck"},
    "Reserved Parking": {"id": 82, "rarity": 1, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "1 in 2 face gives $1"},
    "Mail-In Rebate": {"id": 83, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$5 per discard of rank"},
    "To the Moon": {"id": 84, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "+$1 interest per $5"},
    "Hallucination": {"id": 85, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 in 2 pack creates Tarot"},
    "Fortune Teller": {"id": 86, "rarity": 1, "cost": 6, "chips": 0, "mult": 1, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+1 Mult per Tarot used"},
    "Juggler": {"id": 87, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+1 hand size"},
    "Drunkard": {"id": 88, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+1 discard"},
    "Stone Joker": {"id": 89, "rarity": 2, "cost": 6, "chips": 25, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+25 Chips per Stone"},
    "Golden Joker": {"id": 90, "rarity": 1, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "+$4 end of round"},
    "Lucky Cat": {"id": 91, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.25, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.25, "desc": "X0.25 per Lucky trigger"},
    "Baseball Card": {"id": 92, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X1.5 per Uncommon"},
    "Bull": {"id": 93, "rarity": 2, "cost": 6, "chips": 2, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+2 Chips per $1"},
    "Diet Cola": {"id": 94, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Sell for free Double Tag"},
    "Trading Card": {"id": 95, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "1 discard destroys, +$3"},
    "Flash Card": {"id": 96, "rarity": 2, "cost": 5, "chips": 0, "mult": 2, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+2 Mult per reroll"},
    "Popcorn": {"id": 97, "rarity": 1, "cost": 5, "chips": 0, "mult": 20, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+20 Mult, -4/round"},
    "Spare Trousers": {"id": 98, "rarity": 2, "cost": 6, "chips": 0, "mult": 2, "x_mult": 1.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "TWO_PAIR", "desc": "+2 Mult if Two Pair"},
    "Ancient Joker": {"id": 99, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X1.5 for suit"},
    "Ramen": {"id": 100, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X2 Mult, -0.01 per discard"},
    "Walkie Talkie": {"id": 101, "rarity": 1, "cost": 4, "chips": 10, "mult": 4, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+10 Chips/+4 Mult for 10/4"},
    "Seltzer": {"id": 102, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger 10 hands"},
    "Castle": {"id": 103, "rarity": 2, "cost": 6, "chips": 3, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+3 Chips per suit discard"},
    "Smiley Face": {"id": 104, "rarity": 1, "cost": 4, "chips": 0, "mult": 5, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "+5 Mult for face cards"},
    "Campfire": {"id": 105, "rarity": 3, "cost": 9, "chips": 0, "mult": 0, "x_mult": 1.25, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.25, "desc": "X0.25 per card sold"},
    "Golden Ticket": {"id": 106, "rarity": 1, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$4 for Gold cards"},
    "Mr. Bones": {"id": 107, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Prevent death if 25%"},
    "Acrobat": {"id": 108, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X3 final hand"},
    "Sock and Buskin": {"id": 109, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger face cards"},
    "Swashbuckler": {"id": 110, "rarity": 1, "cost": 4, "chips": 0, "mult": 1, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+Mult x sell values"},
    "Troubadour": {"id": 111, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+2 hand, -1 consumable"},
    "Certificate": {"id": 112, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Random card with seal"},
    "Smeared Joker": {"id": 113, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "H=D, S=C"},
    "Throwback": {"id": 114, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.25, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.25, "desc": "X0.25 per blind skip"},
    "Hanging Chad": {"id": 115, "rarity": 1, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Retrigger first card 2x"},
    "Rough Gem": {"id": 116, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$1 for Diamonds"},
    "Bloodstone": {"id": 117, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "1 in 2 Hearts X1.5"},
    "Arrowhead": {"id": 118, "rarity": 2, "cost": 7, "chips": 50, "mult": 0, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 2, "desc": "+50 Chips for Spades"},
    "Onyx Agate": {"id": 119, "rarity": 2, "cost": 7, "chips": 0, "mult": 7, "x_mult": 1.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "suit_req": 0, "desc": "+7 Mult for Clubs"},
    "Glass Joker": {"id": 120, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.75, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.75, "desc": "X0.75 per Glass destroyed"},
    "Showman": {"id": 121, "rarity": 2, "cost": 5, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Cards may appear multiple"},
    "Flower Pot": {"id": 122, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X3 if all 4 suits"},
    "Blueprint": {"id": 123, "rarity": 3, "cost": 10, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.COPY, "target": EffectTarget.RIGHT_JOKER, "desc": "Copy right Joker"},
    "Wee Joker": {"id": 124, "rarity": 3, "cost": 8, "chips": 8, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "+8 Chips per 2 scored"},
    "Merry Andy": {"id": 125, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+3 discards, -1 hand"},
    "Oops! All 6s": {"id": 126, "rarity": 2, "cost": 4, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Double all odds"},
    "The Idol": {"id": 127, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X2 for rank/suit"},
    "Seeing Double": {"id": 128, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X2 if Club + other suit"},
    "Matador": {"id": 129, "rarity": 2, "cost": 7, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$8 if boss ability"},
    "Hit the Road": {"id": 130, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.5, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 0.5, "desc": "X0.5 per Jack discard"},
    "The Duo": {"id": 131, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "PAIR", "desc": "X2 if Pair"},
    "The Trio": {"id": 132, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "THREE_OF_A_KIND", "desc": "X3 if Three of a Kind"},
    "The Family": {"id": 133, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 4.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "FOUR_OF_A_KIND", "desc": "X4 if Four of a Kind"},
    "The Order": {"id": 134, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "STRAIGHT", "desc": "X3 if Straight"},
    "The Tribe": {"id": 135, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.HAND_BASED, "target": EffectTarget.GLOBAL, "hand_req": "FLUSH", "desc": "X2 if Flush"},
    "Stuntman": {"id": 136, "rarity": 3, "cost": 7, "chips": 250, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+250 Chips, -2 hand"},
    "Invisible Joker": {"id": 137, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "2 rounds duplicate"},
    "Brainstorm": {"id": 138, "rarity": 3, "cost": 10, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.COPY, "target": EffectTarget.LEFT_JOKER, "desc": "Copy left Joker"},
    "Satellite": {"id": 139, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.ECONOMY, "target": EffectTarget.GLOBAL, "desc": "$1 per Planet used"},
    "Shoot the Moon": {"id": 140, "rarity": 1, "cost": 5, "chips": 0, "mult": 13, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+13 Mult per Queen"},
    "Driver's License": {"id": 141, "rarity": 3, "cost": 7, "chips": 0, "mult": 0, "x_mult": 3.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "X3 if 16+ Enhanced"},
    "Cartomancer": {"id": 142, "rarity": 2, "cost": 6, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Create Tarot on blind"},
    "Astronomer": {"id": 143, "rarity": 2, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Planets/Packs free"},
    "Burnt Joker": {"id": 144, "rarity": 3, "cost": 8, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Upgrade first discard"},
    "Bootstraps": {"id": 145, "rarity": 2, "cost": 7, "chips": 0, "mult": 2, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "+2 Mult per $5"},
    "Canio": {"id": 146, "rarity": 4, "cost": 0, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "desc": "X1 per face destroyed"},
    "Triboulet": {"id": 147, "rarity": 4, "cost": 0, "chips": 0, "mult": 0, "x_mult": 2.0, "type": EffectType.SUIT_BASED, "target": EffectTarget.PLAYED_CARDS, "desc": "X2 for Kings/Queens"},
    "Yorick": {"id": 148, "rarity": 4, "cost": 0, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.SCALING, "target": EffectTarget.GLOBAL, "scaling_inc": 1, "desc": "X1 per 23 discards"},
    "Chicot": {"id": 149, "rarity": 4, "cost": 0, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Disable boss blind"},
    "Perkeo": {"id": 150, "rarity": 4, "cost": 0, "chips": 0, "mult": 0, "x_mult": 1.0, "type": EffectType.MODIFIER, "target": EffectTarget.GLOBAL, "desc": "Copy consumable"},
}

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


