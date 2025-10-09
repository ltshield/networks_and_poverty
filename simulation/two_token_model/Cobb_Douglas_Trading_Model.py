# Code generated with ChatGPT's help

from typing import List, Tuple

"""

This code represents an implementation of the Cobb-Douglas Trading Model
Could simulate "rationality" in our agent trading by accounting for their preferences when fulfilling/creating/destroying contracts

As will be seen below, agents have a defined preference for the proportion of their wealth they want in resources vs. in money
This proportion determines how much they buy or sell and could later be used to determine what contracts they look for/create/destroy.

The important thing to recognize about this model is that the "net worth" of they system stays consistent
(net worth of system = money + price*resources)

"""

class Agent:
    def __init__(self, money, resources, propensity_for_resources=0.7):
        self.money = money
        self.resources = resources

        # propensity for money refers to how much of their wealth they want to keep (ie. savings?)
        # the rest of their money is spent on resources
        self.propensity_for_resource = propensity_for_resources
        self.propensity_for_money = (1 - self.propensity_for_resource)

    def calculateNetWorth(self, price):
        return self.money + price * self.resources
    
    def desired_resource(self, price):
        net_worth = self.calculateNetWorth(price)
        if price > 0:
            # calculate how many of resource to buy to get the right proportion
            return (self.propensity_for_resource) * net_worth / price
        # error-catching in case price is an invalid value
        else: 
            return 0.0
    
    def desired_money(self, price):
        net_worth = self.calculateNetWorth(price)
        # calculate how much money you want to get the right proportion
        return (self.propensity_for_money) * net_worth
    
    def want_to_buy_resource(self, price):
        resources_desired_to_buy = self.desired_resource(price)
        return max(0.0, resources_desired_to_buy - self.resources)
    
    def want_to_sell_resource(self, price):
        resources_desired_to_sell = self.desired_resource(price)
        return max(0.0, self.resources - resources_desired_to_sell)
    
def trade_pair(i: Agent, j: Agent, p: float):
    """
    Execute bilateral trades at price p.
    We do BOTH directions: i buys from j (if i wants R and j wants to sell),
    then j buys from i (if j wants R and i wants to sell).
    Each ΔR moved is paid with p*ΔR money the other way.
    """
    # i buys R from j
    buy_i = i.want_to_buy_resource(p)
    sell_j = j.want_to_sell_resource(p)
    
    # will not buy or sell more than desired
    trade = min(buy_i, sell_j)
    if trade > 0:
        # R: j -> i ; M: i -> j
        i.resources += trade
        j.resources -= trade

        i.money -= p * trade
        j.money += p * trade

    # j buys R from i
    buy_j = j.want_to_buy_resource(p)
    sell_i = i.want_to_sell_resource(p)
    trade2 = min(buy_j, sell_i)
    if trade2 > 0:
        j.resources += trade2 
        i.resources -= trade2

        j.money -= p * trade2
        i.money += p * trade2
    
def simulate_round(agents: List[Agent], edges: List[Tuple[int,int]], p: float):
    """
    One 'round' at fixed price p:
      1) Everyone forms Cobb–Douglas targets (implicitly via want_to_buy/sell).
      2) Along each edge, do a bilateral trade.
    Because targets depend on current holdings (M,R), trading early edges
    can change later wants—which is fine for a simple decentralized market.
    """
    for u, v in edges:
        trade_pair(agents[u], agents[v], p)

def total_tokens(agents: List[Agent], p: float):
    totalMoneyInSystem = sum(a.money for a in agents)
    totalResourcesInSystem = sum(a.resources for a in agents)
    totalNetWorthInSystem = sum(a.calculateNetWorth(p) for a in agents)
    return totalMoneyInSystem, totalResourcesInSystem, totalNetWorthInSystem


# Demonstration of how Cobb-Douglas can be used to describe trades between "rational" agents that accounts for their preferences
if __name__ == "__main__":
    # 2 agents, one edge between them
    price = 1.0
    A = Agent(money=10.0, resources=0.0, propensity_for_resources=0.7)   # Alice
    B = Agent(money=0.0,  resources=10.0, propensity_for_resources=0.7)  # Bob
    agents = [A, B]
    edges = [(0, 1)]

    print("Before:")
    for i, a in enumerate(agents):
        print(f"  Agent {i}: M={a.money:.2f}, R={a.resources:.2f}, W={a.calculateNetWorth(price):.2f}")

    simulate_round(agents, edges, price)

    print("\nAfter one round at p=1:")
    for i, a in enumerate(agents):
        print(f"  Agent {i}: M={a.money:.2f}, R={a.resources:.2f}, W={a.calculateNetWorth(price):.2f}")

    totalSysMoney, totalSysResource, totalSysNetWorth = total_tokens(agents, price)
    print(f"\nTotals conserved? M={totalSysMoney:.2f}, R={totalSysResource:.2f}, W={totalSysNetWorth:.2f}")

"""
Potential Violations?

def excess_demand(agents: List[Agent], p: float) -> float:
    # desired consumption minus available supply, computed from pre-trade targets
    x_d = sum(a.desired_resource(p) for a in agents)
    x_s = sum(a.R for a in agents)
    return x_d - x_s

def update_price(p: float, ED: float, supply: float, eta: float = 0.05) -> float:
    # nudges price toward market clearing (ED ≈ 0)
    eps = 1e-9
    return p * (1.0 + eta * ED / (eps + supply))
"""