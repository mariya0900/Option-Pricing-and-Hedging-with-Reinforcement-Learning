# Option-Pricing-and-Hedging-with-Reinforcement-Learning
The Black-Scholes-Merton model remains a cornerstone of quantitative finance, providing
a closed-form solution to price options. Despite its mathematical convenience, assumptions
of the model, such as no-cost continuous rebalancing and log-normal distributions of the
underlying asset, lead to degenerate limits where risk is artificially eliminated. To reinstall
risk as a central component of the valuation, this paper studies Q-Learning Black-Scholes
(QLBS) framework, which formulates option pricing and hedging as a dicrete-time Markov
Decision Process. By utilizing Reinforcement Learning, governed by Bellman Optimality,
we generate the option price and optimal hedge simultaneously, demonstrating a fully datadriven,
model-free approach to option pricing. In this repository, I consider QLBS model to
price and hedge vanilla European options first via Dynamic Programming, and then via
Fitted-Q-Iteration methodology.
ii
