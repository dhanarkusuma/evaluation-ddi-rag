# Adjustment Architecture

## Loader

### brand_ref_concept (dict[str, list[str]])

```
    Source: RXNORM_BRAND_PRODUCTS.
    Keyed by both IN and PIN RxCUIs: maps rxcui (IN or PIN) -> list[brand_name] for all homogeneous substance brands (4,034 single-IN brands and 1,204 single-PIN brands).
```

It should be contains
Key: string Rxcui (IN or PIN) --correct
Value: List of Brands --correct

But we should change how we load them.
If brand and its product has same ingredient/precise_ingredient it will be added to brand_ref_concept.
Product's ingredients/precise_ingredients not only single substance. But the multiple subtances also adedd.

For example:

```
Brand: X
Products: X 10ML, X 15ML.
X 10ML, [paracetamol, ibuprofen],
X 15ML, [paracetamol, ibuprofen].

it'll insert as:
Key: paracetamol 
brand: ['X']

Key: ibuprofen
brand: 'X'
```

### product_ref_concept (dict[str, list[str]])

```
    Source: RXNORM_BRAND_PRODUCTS.
    Keyed by both IN and PIN RxCUIs: maps rxcui (IN or PIN) -> list[product_name] for included products.
```

Product also similar with brand
It should be contains
Key: string Rxcui (IN or PIN) --correct
Value: List of Brands --correct

But we should change how we load them.
Product's ingredients/precise_ingredients not only single substance. But the multiple subtances also adedd.

For Product we dont need to compare that all products has similar substance..
All product ken

For example:

```
Products: X 10ML, X 15ML.
X 10ML, [paracetamol, ibuprofen],
X 15ML, [paracetamol, ibuprofen, omeprazole].

it'll insert as:
Key: paracetamol 
Product: ['X 10ML', 'X 15ML']

Key: ibuprofen
Product: ['X 10ML', 'X 15ML']

Key: omeprazole
Product: ['X 15ML']
```

## DDI Pair

Current state is correct
But i want to added, unresolved substance in ddi pair

it'll still added, but in different loader

unresolved_ddi_pair.
Because we will test ddi-kg for ddi that have unresolved participant.
