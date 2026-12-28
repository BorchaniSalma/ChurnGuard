# 0009. Choose the decision threshold by cross-validation to maximise F1

**Status:** accepted (step 3)

## Context

A classifier gives a probability; a customer is predicted to leave when it is
above a threshold. The default of 0.5 suits balanced classes, but only about one
customer in five leaves. Cross-validation showed the best F1 near 0.3 to 0.4,
about 0.03 higher than at 0.5.

## Decision

Wrap the model in scikit-learn's `TunedThresholdClassifierCV`, which picks the
threshold that maximises F1 with 5-fold cross-validation on the training data,
then refits the model on all of it. The deployed model uses a threshold of 0.30.

## Alternatives

- **A threshold that minimises cost:** the right choice for a bank, since a
  missed leaver (a lost customer) usually costs more than a false alarm (an
  unneeded retention offer). It needs real costs; inventing them would make the
  numbers look precise when they are not. It becomes a setting when the costs are
  known.
- **Class weights** (`class_weight="balanced"`): moves the decision in a similar
  way but changes the probabilities, which then no longer mean "chance of
  leaving".
- **A hand-picked threshold:** not repeatable after each retraining.

## Consequences

- The threshold is re-chosen at every retraining, on the training data only.
- F1 stays the measure the monitoring loop compares, so the threshold and the
  drift check optimise the same thing.
- The probabilities keep their meaning (Brier score 0.098 on the test data), so
  they can be shown to people and explained later.
