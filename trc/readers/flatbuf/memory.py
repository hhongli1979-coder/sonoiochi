#%%
import numpy as np

class mem:

	def __init__(self):
		self.heap = 0
		self.arena = {}
		self.alloc = {}
		
	def align(self,val,a):
		return int(np.ceil(val/a)*a)
		
	def find_chunk(self,size):
		found = []
		addr = None
		for a in self.arena.keys():
			if self.arena[a] >= size:
				found.append(a)
		if len(found) > 0:
			addr = min(found,key=lambda t:self.arena[t])
		return addr
		
	def reorder(self,addr):
		length=self.arena[addr]
		#after
		post = addr + length
		p = self.arena.get(post,None)
		if p!= None:
			self.arena.update({addr:length + p})
			self.arena.pop(post)
		#before
		lower = [x for x in self.arena.keys() if x < addr]
		if len(lower) > 0:
			last=max(lower)
			if last + self.arena[last] == addr:
				self.arena.update({last:self.arena[last] + self.arena[addr]})
				self.arena.pop(addr)
	
	def malloc(self,size,align=32):
		size = self.align(size,align)
		addr = self.find_chunk(size)
		if addr is None:
			if len(self.arena) > 0:
				addr = max(self.arena)
				if addr + self.arena[addr] < self.heap:
					addr = self.heap
				else:
					self.arena.pop(addr)
			else:
				addr = self.heap
			self.heap = addr + size
		else:
			if self.arena[addr] > size:
				self.arena.update({addr + size: self.arena[addr] - size})
			self.arena.pop(addr)
		self.alloc.update({addr:size})
		return addr
	
	def free(self,addr):
		self.arena.update({addr:self.alloc[addr]})
		self.alloc.pop(addr)
		self.reorder(addr)
	
file=open("memory.txt","r")
m = mem()
accum = 0
max_alloc = 0
map={}
while True:
	line = file.readline()
	# if line is empty
	# end of file is reached
	if not line:
		break
	data = line.split()
	val = int(data[2])
	val = m.align(val,32)
	if data[0] == "malloc":
		offset = m.malloc(val)
		map[data[1]] = offset

		accum += val
		if max_alloc < accum:
			max_alloc = accum
	else:
		offset=map.get(data[1],None)
		if not offset is None:
			m.free(offset)
			accum -= val	
print (m.heap, max_alloc)
file.close()	


# %%
