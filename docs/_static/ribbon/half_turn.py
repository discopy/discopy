"""Regenerate both README equations and the docs favicon with

    uv run docs/_static/ribbon/half_turn.py
"""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from discopy.ribbon import Box, Ty


# A local half turn changes face. Both snakes expand the same dual box.
h = Box("h+", Ty("X+"), Ty("X-"))
snake = h.transpose()
same_hand = h.transpose(left=True)
assert snake == h.r.transpose_box(0)
assert same_hand == h.r.transpose_box(0, left=True)

black, orange = '#191919', '#FF8C00'


def canvas(width='1700', height='512', view='0 0 332 100',
           label='Half-turn snake equation'):
    svg = Element('svg', xmlns='http://www.w3.org/2000/svg',
                  width=width, height=height, viewBox=view,
                  role='img', **{'aria-label': label})
    defs = SubElement(svg, 'defs')

    def gradient(name, stops):
        grad = SubElement(defs, 'linearGradient', id=name,
                          gradientUnits='userSpaceOnUse', x1='0', x2='0',
                          y1='-14', y2='14')
        for offset, colour, opacity in stops:
            SubElement(grad, 'stop', offset=str(offset), **{
                'stop-color': colour, 'stop-opacity': str(opacity)})

    gradient('rim', [(0, black, 1), (.26, '#47423d', 1), (.49, '#ffc578', 1),
                     (.75, '#b55400', 1), (1, orange, 1)])
    gradient('shade', [(t, '#190c00', alpha) for t, alpha in
                       [(0, 0), (.47, .532), (.55, .7), (1, 0)]])
    return svg


def ribbon(svg, diagram, centre):
    """Reflect the bends independently of the handedness of the turn."""
    drawing = diagram.to_drawing()
    ports = {(n.kind, getattr(n, 'j', None), n.i): p
             for n, p in drawing.positions.items() if n.kind != 'box'}
    start, end = ports['dom', None, 0], ports['cod', None, 0]
    straight = start.x == end.x
    transform = f'translate({centre} 50)'
    if straight:
        # The dual turns the whole drawing through 180 degrees in the page.
        transform += ' rotate(180)'
    group = SubElement(svg, 'g', transform=transform)
    width = 8.5
    bends = group
    if not straight:
        axis = ports['box_dom', 1, 0].x
        pitch = 68 / abs(start.x - end.x)
        radius = pitch * abs(start.x - axis) / 2
        outer, inner = radius + width, radius - width
        if start.x < end.x:
            bends = SubElement(group, 'g', transform='scale(-1 1)')
    for colour, angle, boundary in [(black, 0, end), (orange, 180, start)]:
        tip = 80 * abs(boundary.y / drawing.height - .5)
        if straight:
            bend = f'V{-tip}H{width}V-14'
        else:
            x = -abs(boundary.x - axis) * pitch
            bend = (f'a{inner} {inner} 0 0 0 {-2*inner} 0V{tip}H{x-width}V-14'
                    f'a{outer} {outer} 0 0 1 {2*outer} 0')
        if colour == black:
            SubElement(bends, 'path', d=f'M{-width} -14{bend}',
                       fill='none', stroke='white',
                       **{'stroke-width': '4', 'stroke-linejoin': 'round'})
        SubElement(bends, 'path', fill=colour, transform=f'rotate({angle})',
                   d=f'M-3 0C-6 -3 {-width} -7 {-width} -14'
                     f'{bend}C{width} -7 6 -3 3 0Z')
    SubElement(group, 'path', fill='url(#shade)',
               d=f'M{-width} -14H{width}C{width} -7 6 -3 3 0'
                 f'C6 3 {width} 7 {width} 14H{-width}'
                 f'C{-width} 7 -6 3 -3 0C-6 -3 {-width} -7 {-width} -14Z')
    # The far edge slips under the rim. The near edge follows it halfway.
    SubElement(group, 'path', fill='white',
               d='M10.5 -14C10.5 -7 7 -3 3 0C6 -3 8.5 -7 8.5 -14Z'
                 'M-10.5 -14C-10.5 -6 -7 -2 -3.9 .6'
                 'C-1.42 2.68 1.375 4.25 3.875 6.625'
                 'L-1 0C-4 -4 -8.5 -8 -8.5 -14Z')
    SubElement(group, 'path', fill='url(#rim)',
               d=f'M{-width} -14C{-width} -8 -6 -4 -3 0C0 4 {width} 9 {width} 14'
                 f'C{width} 7 6 4 3 0C0 -4 {-width} -9 {-width} -14Z')


def study(ink):
    svg = canvas()
    ribbon(svg, snake, 50)
    ribbon(svg, h.r, 166)
    ribbon(svg, same_hand, 282)
    for x in (126, 206):
        SubElement(svg, 'path', stroke=ink, d=f'M{x-11} 45h22m-22 10h22',
                   **{'stroke-width': '4'})
    return tostring(svg, encoding='utf-8')


def logo():
    """The snake alone on a white tile, which dark tab bars need."""
    svg = canvas('64', '64', '0 0 100 100', 'Half-turn ribbon snake')
    SubElement(svg, 'rect', width='100', height='100', rx='20', fill='white')
    ribbon(svg, snake, 50)
    return tostring(svg, encoding='utf-8')


if __name__ == '__main__':
    for background, ink in [('white', black), ('black', 'white')]:
        output = Path(__file__).resolve().with_name(f'snake-on-{background}.svg')
        output.write_bytes(study(ink))
    Path(__file__).resolve().parent.with_name('logo.svg').write_bytes(logo())
