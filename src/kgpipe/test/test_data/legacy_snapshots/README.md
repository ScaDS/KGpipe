# Published configuration snapshots

Unchanged copies of four files from
[kgpipe-experiment-results](https://github.com/Vehnem/kgpipe-experiment-results)
(commit `073d914a76d35e8868f27719988b71bdb09c41ab`, directory
`parameter_search/{rdf,text,text_sampled}/`). Each file name is the
configuration hash under which the result was published.

`test_legacy_hash.py` checks that `legacy_config_hash` still produces those
names. Do not edit or reformat the JSON files, and do not regenerate them: a
failing test means published results can no longer be matched to their
configuration.
