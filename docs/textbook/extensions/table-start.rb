# asciidoctor-pdf does not keep a caption with its table: at the bottom of a page the caption (or the caption and the header
# row) stayed there alone, and the rows began on the next page. A table with a caption now starts on a new page unless
# the caption, the header and a row of two lines fit. The heading above needs the same room: heading-min-height-after
# in pdf-theme.yml is larger than ROOM. Loaded by asciidoctor-pdf (-r in antora-assembler*.yml).
require 'asciidoctor-pdf'

module AegisTableStart
  ROOM = 90 # points

  def convert_table node
    advance_page if node.title? && !scratch? && !at_page_top? && cursor < ROOM
    super
  end
end

Asciidoctor::PDF::Converter.prepend AegisTableStart
