As a Senior Python Engineer, I have two questions regarding DDI distribution and relationship handling.

### 1. DDI Pair Distribution

How do you currently distribute DDI pairs across these three categories?

- IN-IN
- IN-PIN
- PIN-PIN

Please explain the current sampling or allocation logic and how the distribution is determined.

### 2. DDI Inheritance Between IN and PIN

I want to clarify an important rule regarding how DDI relationships should propagate between IN (Ingredient) and PIN (Precise Ingredient).

Consider the following example:

- `Y` is an IN (canonical ingredient).
- `Y1` and `Y2` are PINs representing different precise forms of `Y`.
- `X` is another IN.

DDI records may contain the following relationships:

```text
(X, Y)
(X, Y1)
(X, Y2)
```

**Rule 1: Preserve existing explicit DDI records.**

If the DDI dataset already contains explicit interaction records for `(X, Y1)` and `(X, Y2)`, those records must be preserved.

Do not overwrite or replace them with the DDI record from `(X, Y)`.

In other words, explicit DDI records for a specific PIN must take precedence over inherited relationships from its parent IN.

**Rule 2: Inherit DDI relationships only when explicit PIN-level records are absent.**

Consider another example:

- `Z` is an IN.
- `Z1` and `Z2` are PINs representing precise forms of `Z`.
- The DDI dataset contains an interaction record `(X, Z)`.
- However, there are no explicit DDI records for `(X, Z1)` or `(X, Z2)`.

In this case, the DDI relationship `(X, Z)` should also apply to queries involving `(X, Z1)` and `(X, Z2)`.

The canonical IN-level DDI relationship should therefore serve as a fallback for its PINs when no explicit PIN-level DDI record exists.

### Expected Behavior

| DDI records | Expected behavior |
| --- | --- |
| `(X, Y)`, `(X, Y1)`, `(X, Y2)` | Preserve all explicit records. Do not override PIN-level records. |
| `(X, Z)` only | Allow `(X, Z1)` and `(X, Z2)` to inherit the IN-level relationship. |
| `(X, Z)` and `(X, Z1)` | Preserve `(X, Z1)` explicitly; allow `(X, Z2)` to inherit from `(X, Z)`. |

### Important Constraints

1. Never overwrite explicit PIN-level DDI records with IN-level records.
2. IN-level DDI records should provide fallback relationships for their PINs.
3. Apply inheritance only when the corresponding explicit PIN-level relationship is absent.
4. Preserve the original DDI source and severity information when determining which relationship applies.

Before implementing anything, please inspect the current code and explain:

- How IN-IN, IN-PIN, and PIN-PIN pairs are currently distributed.
- How DDI relationships are currently resolved between IN and PIN.
- Whether the current implementation already supports this inheritance behavior.
- What is the smallest change needed to implement the expected behavior.

Do not modify any code yet. First provide your analysis and proposed solution.
