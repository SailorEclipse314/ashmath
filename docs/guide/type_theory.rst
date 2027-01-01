Type theory
===========

.. currentmodule:: ashmath

A type says what kind of thing something is: a number, a list of numbers, or a function from numbers to lists. Types keep programs from going wrong.
If they can say more, they become statements, and programs become proofs. This page starts with the first and ends with the second.

Types that are found
--------------------

A `TypedProgram` is written without any types, and ashmath finds them:

>>> TypedProgram("1 + 2 < 4").type()
'Bool'
>>> TypedProgram(r"\f g x. f (g x)").type()
'(a -> b) -> (c -> a) -> c -> b'

``\f g x. ...`` is a function with three inputs, as in the `LambdaTerm` of :doc:`computability`. The letters a, b and c stand for any type, so this is
the most general one. Something that would mix types up has none, and the error says where:

>>> try:
...     TypedProgram("[1, 2, true]").type()
... except TypingError as error:
...     print(error)
in [1, 2, true], true has the type Bool, but Int is needed

What gets a name with ``let`` can be used with several types. ``let rec`` is for functions that use themselves:

>>> p = TypedProgram('''
...     let rec map f some = if is_empty some then [] else f (head some) :: map f (tail some) in
...     (map (\\x. x*x) [1, 2, 3], map not [true, false])''')
>>> p.type(), p.value()
('List Int * List Bool', ([1, 4, 9], [False, True]))

Types as inputs
---------------

In System F a function can take a type, and you write all types yourself. ``/\a. ...`` is a function of a type a, and ``f [Nat]`` gives it one. A `SystemFTerm` checks them:

>>> SystemFTerm(r"/\a. \x : a. x").type()
'forall a. a -> a'
>>> SystemFTerm(r"(/\a. \x : a. x) [Nat] 3").to_int()
3

This goes further than what can be found by itself. An input can be a function for all types, and then it is possible to use it on itself:

>>> SystemFTerm(r"\x : forall a. a -> a. x [forall a. a -> a] x").type()
'(forall a. a -> a) -> forall a. a -> a'

Nothing has to be built in, as numbers and lists are only functions. Still, every term with a type comes to an end. In F-omega there are also functions from types to
types, such as the one that makes the type of pairs:

>>> Pair = r"\a b : *. forall c. (a -> b -> c) -> c"
>>> SystemFTerm.kind(Pair)
'* -> * -> *'
>>> first = SystemFTerm(r"/\a b. \p : Pair a b. p [a] (\(x : a) (y : b). x)", Pair=Pair)
>>> first.type(), first.system()
('forall a b. (forall c. (a -> b -> c) -> c) -> a', 'F-omega')

Types that depend on values
---------------------------

In a `TypeTheory`, types can contain values. ``Vector Nat 2`` is the type of lists with two numbers:

>>> T = TypeTheory()
>>> T.type("add 1 (add 2 empty)")
'Vector Nat 2'

``(n : Nat) -> Vector Nat n`` is the type of functions that give for each n a list with n numbers. An input in curly brackets is found by itself. This function gives
the first thing of a list, and its type doesn't let you use it on an empty one:

>>> T.define("top", r"\{A n} v. Vector.rec (\m _. Nat.rec (\_. Type) Unit (\_ _. A) m) star (\x _ _. x) v",
...          "{A : Type} {n : Nat} -> Vector A (succ n) -> A")
>>> T.normal_form("top (add 5 (add 6 empty))")
'5'
>>> try:
...     T.type("top (empty {Nat})")
... except TypingError as error:
...     print(error)
empty has the type Vector Nat 0, but Vector Nat (succ _) is needed

Statements are types
--------------------

A statement is the type of its proofs:

=================================  ======================  ==============================================
Statement                          Type                    A proof is
=================================  ======================  ==============================================
if A, then B                       ``A -> B``              a function from proofs of A to proofs of B
A and B                            ``A * B``               a pair
A or B                             ``A + B``               ``left a`` or ``right b``
false, and "not A"                 ``Empty``,              there is none for Empty
                                   ``A -> Empty``
for all x in A, B                  ``(x : A) -> B``        a function
there is an x in A with B          ``(x : A) * B``         a pair of such an x and a proof
a and b are the same               ``a = b``               ``refl``, if both become the same
=================================  ======================  ==============================================

>>> T.check(r"\A B p. pair (second p) (first p)", "(A B : Type) -> A * B -> B * A")
True
>>> T.check("refl", "2 + 2 = 4"), T.check("refl", "2 + 2 = 5")
(True, False)
>>> T.check("pair 3 refl", "(n : Nat) * (n * n = 9)")         # there is a number whose square is 9
True

These are the proofs of intuitionistic logic. `IntuitionisticFormula` finds them by itself for statements without "for all". See :doc:`nonclassical_logic`.

Induction
---------

plus works by going down in its first input. So ``0 + n`` becomes n right away, but ``n + 0`` doesn't, because nothing is known about n:

>>> T.check(r"\n. refl", "(n : Nat) -> 0 + n = n"), T.check(r"\n. refl", "(n : Nat) -> n + 0 = n")
(True, False)

It needs an induction. That is what ``Nat.rec`` does. It is also the only way to write a recursion:

>>> print(T.type("Nat.rec"))
(P : Nat -> Type) -> P 0 -> ((x : Nat) -> P x -> P (succ x)) -> (x : Nat) -> P x

First you say what to make for each number, then you make it for 0, and then for ``succ x`` from the one for x:

>>> T.define("plus_zero", r"\n. Nat.rec (\k. k + 0 = k) refl (\k known. congruent succ known) n", "(n : Nat) -> n + 0 = n")
>>> T.define("plus_succ", r"\m n. Nat.rec (\k. k + succ n = succ (k + n)) refl (\k known. congruent succ known) m",
...          "(m n : Nat) -> m + succ n = succ (m + n)")
>>> T.define("plus_commutative", r'''\m n. Nat.rec (\k. k + n = n + k) (symmetric (plus_zero n))
...     (\k known. transitive (congruent succ known) (symmetric (plus_succ n k))) m''', "(m n : Nat) -> m + n = n + m")
>>> T.type("plus_commutative 2")
'(n : Nat) -> 2 + n = n + 2'

define raises an error if the proof is wrong, and says where. check only says True or False.

Such proofs are easier to make one step at a time. With ``T.start_proof`` you see what is left after each step, and never have to write a ``rec``. See
:doc:`interactive_proofs`.

Types of your own
-----------------

data adds a type with its constructors, and with its own ``rec``:

>>> T.data('''
...     Tree (A : Type)
...       leaf : Tree A
...       node : Tree A -> A -> Tree A -> Tree A''')
>>> T.define("mirror", r"\t. Tree.rec (\_. Tree _) leaf (\l x r m n. node n x m) t", "{A : Type} -> Tree A -> Tree A")
>>> T.normal_form("mirror (node (node leaf 1 leaf) 2 leaf)")
'node leaf 2 (node leaf 1 leaf)'

The m and n are what was made for l and r. A type can also be a statement of its own, such as "n is even":

>>> T.data('''
...     Even : Nat -> Type
...       even_zero : Even 0
...       even_next : {n : Nat} -> Even n -> Even (succ (succ n))''')
>>> T.check("even_next (even_next even_zero)", "Even 4")
True

Some types would break everything, and are refused:

>>> try:
...     T.data('''
...         Liar
...           lie : (Liar -> Empty) -> Liar''')
... except TypingError as error:
...     print(error)
lie may only have Liar itself as an input, or functions that end in it. Otherwise there would be proofs of everything

Assumptions
-----------

"A or not A" has no proof here. You can assume it, and then you have ordinary logic. rests_on says what a proof needs:

>>> T.assume("excluded_middle", "(A : Type) -> A + (A -> Empty)")
>>> T.define("not_not", r"\A f. case (excluded_middle A) (\a. a) (\g. absurd (f g))", "(A : Type) -> ((A -> Empty) -> Empty) -> A")
>>> T.rests_on("not_not"), T.rests_on("plus_commutative")
(['excluded_middle'], [])

Levels
------

``Type`` is itself in ``Type 1``, that in ``Type 2``, and so on. A type of all types would lead to a contradiction (Girard). ``=``, ``*`` and ``+`` find
their level by themselves. For other names write it: ``List^1`` is for lists of things in Type 1.

>>> T.type("Nat = Bool"), T.type("cons^1 Nat (cons^1 Bool nil^1)")
('Type 1', 'List^1 Type')

.. note::

   Proofs are only searched for in small steps, with ``auto`` in :doc:`interactive_proofs`. There is no rule that two functions are equal if they give the same for every input. For proofs in ordinary logic where small steps are
   filled in, see :doc:`proof_system` and :doc:`higher_order_logic`.
