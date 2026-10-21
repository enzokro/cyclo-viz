"""External validation: the toolbox against published data and standards (`spooner`), beside the
field's other open implementations run as published (`field`), beside Antoni's MATLAB reference
run in GNU Octave (`antoni`), and beside Da Costa's SSCA, the published source of MATLAB's
commP25ssca, also in Octave (`dacosta`), all fetched on demand.

Not part of the installed package and not in the default test run (it needs the network once,
and a few minutes): `pytest validation`, or `python -m validation.spooner`, `… .field`,
`… .antoni` and `… .dacosta` for the tables."""
