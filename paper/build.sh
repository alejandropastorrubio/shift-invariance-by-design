#!/bin/bash
# Compile the paper with tectonic (runs BibTeX automatically) and print warnings.
cd "$(dirname "$0")" && mkdir -p build
tectonic -X compile main.tex --outdir build --keep-logs --keep-intermediates > build/console.txt 2>&1
status=$?
grep -E "^! |Overfull|Underfull \\\\hbox \(badness 10000|Warning: (Reference|Citation)|undefined|Output written" build/main.log | sed 's/^/  /' | sort | uniq -c | sort -rn | head -30
[ $status -ne 0 ] && tail -15 build/console.txt
exit $status
