# RouteReceipt offline fixture demo.
#
# Runs the same script as docs/demo.cast against tests/fake_llamacpp.py, so the
# output is a real CLI run, not a mock-up. Render with:
#
#     vhs docs/demo.tape
#
# which writes docs/demo.gif. The committed docs/demo.cast is the source of
# truth for the README; this tape is the GIF-friendly rendering of the same run.

Output docs/demo.gif

Set Shell "bash"
Set FontFamily "Menlo, DejaVu Sans Mono, monospace"
Set FontSize 14
Set Width 1100
Set Height 760
Set Padding 24
Set Theme "Dracula"

Type "bash docs/demo.sh"
Enter
Sleep 25s
