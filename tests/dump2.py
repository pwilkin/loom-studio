import sys, re
from html.parser import HTMLParser

class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.labels = []      # (classes, text)
        self.cur = None
        self.op_count = 0
        self.cont_count = 0
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get('class', '')
        if tag == 'rect' and 'kernel-op' in cls: self.op_count += 1
        if tag == 'rect' and 'kcontainer' in cls: self.cont_count += 1
        if tag == 'text' and 'kcontainer-label' in cls:
            self.cur = [cls, '']
        if self.cur is not None:
            self.stack.append(tag)
    def handle_data(self, data):
        if self.cur is not None:
            self.cur[1] += data
    def handle_endtag(self, tag):
        if self.cur is not None and tag == 'text':
            self.labels.append(tuple(self.cur))
            self.cur = None

html = sys.stdin.read()
p = P()
p.feed(html)
print(f'op-boxes={p.op_count} containers={p.cont_count}')
for cls, txt in p.labels:
    print(f'  [{cls}] {txt.strip()[:130]}')
