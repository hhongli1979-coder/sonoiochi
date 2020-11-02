# Copyright 2020 Huawei Technologies Co., Ltd
2	#
3	# Licensed under the Apache License, Version 2.0 (the "License");
4	# you may not use this file except in compliance with the License.
5	# You may obtain a copy of the License at
6	#
7	# http://www.apache.org/licenses/LICENSE-2.0
8	#
9	# Unless required by applicable law or agreed to in writing, software
10	# distributed under the License is distributed on an "AS IS" BASIS,
11	# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
12	# See the License for the specific language governing permissions and
13	# limitations under the License.
14	# ============================================================================
15	
16	import numpy as np
17	import pytest
18	
19	import mindspore.context as context
20	import mindspore.nn as nn
21	from mindspore import Tensor
22	from mindspore.ops import operations as P
23	
24	
25	class NetUnique(nn.Cell):
26	    def __init__(self):
27	        super(NetUnique, self).__init__()
28	        self.unique = P.Unique()
29	
30	    def construct(self, x):
31	        x_unique, x_idx = self.unique(x)
32	        return x_unique, x_idx
33	
34	
35	@pytest.mark.level0
36	@pytest.mark.platform_x86_gpu_training
37	@pytest.mark.env_onecard
38	def test_unique_1d():
39	    x = Tensor(np.array([4, 5, 1, 2, 3, 3, 4, 5]).astype(np.float32))
40	    exp_output = np.array([1, 2, 3, 4, 5, 4, 5, 5]).astype(np.float32)
41 2	    exp_idx = np.array([3, 4, 0, 1, 2, 2, 3, 4]).astype(np.int32)
42	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
43	    net = NetUnique()
44	    x_unique, x_idx = net(x)
45	    assert (x_unique.asnumpy() == exp_output).all()
46	    assert (x_idx.asnumpy() == exp_idx).all()
47	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
48	    net = NetUnique()
49	    x_unique, x_idx = net(x)
50	    assert (x_unique.asnumpy() == exp_output).all()
51	    assert (x_idx.asnumpy() == exp_idx).all()
52	
53	
54	@pytest.mark.level0
55	@pytest.mark.platform_x86_gpu_training
56	@pytest.mark.env_onecard
57	def test_unique_1d_float():
58	    x = Tensor(np.array([0.4, 0.5, 1.23, 2.2, 12.43, 12.43, 0.4, 0.5]).astype(np.float32))
59	    exp_output = np.array([0.4, 0.5, 1.23, 2.2, 12.43, 2.2, 12.43, 12.43]).astype(np.float32)
60	    exp_idx = np.array([0, 1, 2, 3, 4, 4, 0, 1]).astype(np.int32)
61	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
62	    net = NetUnique()
63	    x_unique, x_idx = net(x)
64	    assert (x_unique.asnumpy() == exp_output).all()
65	    assert (x_idx.asnumpy() == exp_idx).all()
66	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
67	    net = NetUnique()
68	    x_unique, x_idx = net(x)
69	    assert (x_unique.asnumpy() == exp_output).all()
70	    assert (x_idx.asnumpy() == exp_idx).all()
71	
72	
73	@pytest.mark.level0
74	@pytest.mark.platform_x86_gpu_training
75	@pytest.mark.env_onecard
76	def test_unique_1d_sorted():
77	    x = Tensor(np.array([1, 1, 2, 4, 4, 4, 7, 8, 8]).astype(np.float32))
78	    exp_output = np.array([1, 2, 4, 7, 8, 4, 7, 8, 8]).astype(np.float32)
79	    exp_idx = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4]).astype(np.int32)
80	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
81	    net = NetUnique()
82	    x_unique, x_idx = net(x)
83	    assert (x_unique.asnumpy() == exp_output).all()
84	    assert (x_idx.asnumpy() == exp_idx).all()
85	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
86	    net = NetUnique()
87	    x_unique, x_idx = net(x)
88	    assert (x_unique.asnumpy() == exp_output).all()
89	    assert (x_idx.asnumpy() == exp_idx).all()
90	
91	
92	@pytest.mark.level0
93	@pytest.mark.platform_x86_gpu_training
94	@pytest.mark.env_onecard
95	def test_unique_zeros():
96	    x = Tensor(np.zeros(1000).astype(np.float32))
97	    exp_output = np.zeros(1000).astype(np.float32)
98	    exp_idx = np.zeros(1000).astype(np.int32)
99	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
100	    net = NetUnique()
101	    x_unique, x_idx = net(x)
102	    assert (x_unique.asnumpy() == exp_output).all()
103	    assert (x_idx.asnumpy() == exp_idx).all()
104	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
105	    net = NetUnique()
106	    x_unique, x_idx = net(x)
107	    assert (x_unique.asnumpy() == exp_output).all()
108	    assert (x_idx.asnumpy() == exp_idx).all()
109	
110	
111	@pytest.mark.level0
112	@pytest.mark.platform_x86_gpu_training
113	@pytest.mark.env_onecard
114	def test_unique_large():
115	    x_np1 = np.arange(100)
116	    x_np2 = np.arange(100, 200)
117	    x_np3 = np.arange(200, 300)
118	    x_np = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3))
119	    x = Tensor(x_np.astype(np.float32))
120	    exp_output = np.arange(300).astype(np.float32)
121	    exp_idx = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3)).astype(np.int32)
122	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
123	    net = NetUnique()
124	    x_unique, x_idx = net(x)
125	    assert (x_unique.asnumpy()[:300] == exp_output).all()
126	    assert (x_idx.asnumpy() == exp_idx).all()
127	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
128	    net = NetUnique()
129	    x_unique, x_idx = net(x)
130	    assert (x_unique.asnumpy()[:300] == exp_output).all()
131	    assert (x_idx.asnumpy() == exp_idx).all()
132	
133	
134	@pytest.mark.level0
135	@pytest.mark.platform_x86_gpu_training
136	@pytest.mark.env_onecard
137	def test_unique_1d_half():
138	    x = Tensor(np.array([0.4, 0.5, 1.23, 2.2, 12.43, 12.43, 0.4, 0.5]).astype(np.float16))
139	    exp_output = np.array([0.4, 0.5, 1.23, 2.2, 12.43, 2.2, 12.43, 12.43]).astype(np.float16)
140	    exp_idx = np.array([0, 1, 2, 3, 4, 4, 0, 1]).astype(np.int32)
141	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
142	    net = NetUnique()
143	    x_unique, x_idx = net(x)
144	    assert (x_unique.asnumpy() == exp_output).all()
145	    assert (x_idx.asnumpy() == exp_idx).all()
146	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
147	    net = NetUnique()
148	    x_unique, x_idx = net(x)
149	    assert (x_unique.asnumpy() == exp_output).all()
150	    assert (x_idx.asnumpy() == exp_idx).all()
151	
152	
153	@pytest.mark.level0
154	@pytest.mark.platform_x86_gpu_training
155	@pytest.mark.env_onecard
156	def test_unique_1d_sorted_half():
157	    x = Tensor(np.array([1, 1, 2, 4, 4, 4, 7, 8, 8]).astype(np.float16))
158	    exp_output = np.array([1, 2, 4, 7, 8, 4, 7, 8, 8]).astype(np.float16)
159	    exp_idx = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4]).astype(np.int32)
160	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
161	    net = NetUnique()
162	    x_unique, x_idx = net(x)
163	    assert (x_unique.asnumpy() == exp_output).all()
164	    assert (x_idx.asnumpy() == exp_idx).all()
165	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
166	    net = NetUnique()
167	    x_unique, x_idx = net(x)
168	    assert (x_unique.asnumpy() == exp_output).all()
169	    assert (x_idx.asnumpy() == exp_idx).all()
170	
171	
172	@pytest.mark.level0
173	@pytest.mark.platform_x86_gpu_training
174	@pytest.mark.env_onecard
175	def test_unique_zeros_half():
176	    x = Tensor(np.zeros(1000).astype(np.float16))
177	    exp_output = np.zeros(1000).astype(np.float16)
178	    exp_idx = np.zeros(1000).astype(np.int32)
179	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
180	    net = NetUnique()
181	    x_unique, x_idx = net(x)
182	    assert (x_unique.asnumpy() == exp_output).all()
183	    assert (x_idx.asnumpy() == exp_idx).all()
184	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
185	    net = NetUnique()
186	    x_unique, x_idx = net(x)
187	    assert (x_unique.asnumpy() == exp_output).all()
188	    assert (x_idx.asnumpy() == exp_idx).all()
189	
190	
191	@pytest.mark.level0
192	@pytest.mark.platform_x86_gpu_training
193	@pytest.mark.env_onecard
194	def test_unique_large_half():
195	    x_np1 = np.arange(100)
196	    x_np2 = np.arange(100, 200)
197	    x_np3 = np.arange(200, 300)
198	    x_np = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3))
199	    x = Tensor(x_np.astype(np.float16))
200	    exp_output = np.arange(300).astype(np.float16)
201	    exp_idx = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3)).astype(np.int32)
202	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
203	    net = NetUnique()
204	    x_unique, x_idx = net(x)
205	    assert (x_unique.asnumpy()[:300] == exp_output).all()
206	    assert (x_idx.asnumpy() == exp_idx).all()
207	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
208	    net = NetUnique()
209	    x_unique, x_idx = net(x)
210	    assert (x_unique.asnumpy()[:300] == exp_output).all()
211	    assert (x_idx.asnumpy() == exp_idx).all()
212	
213	
214	@pytest.mark.level0
215	@pytest.mark.platform_x86_gpu_training
216	@pytest.mark.env_onecard
217	def test_unique_1d_int32():
218	    x = Tensor(np.array([4, 5, 1, 2, 3, 3, 4, 5]).astype(np.int32))
219	    exp_output = np.array([1, 2, 3, 4, 5, 4, 5, 5]).astype(np.int32)
220	    exp_idx = np.array([3, 4, 0, 1, 2, 2, 3, 4]).astype(np.int32)
221	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
222	    net = NetUnique()
223	    x_unique, x_idx = net(x)
224	    assert (x_unique.asnumpy() == exp_output).all()
225	    assert (x_idx.asnumpy() == exp_idx).all()
226	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
227	    net = NetUnique()
228	    x_unique, x_idx = net(x)
229	    assert (x_unique.asnumpy() == exp_output).all()
230	    assert (x_idx.asnumpy() == exp_idx).all()
231	
232	
233	@pytest.mark.level0
234	@pytest.mark.platform_x86_gpu_training
235	@pytest.mark.env_onecard
236	def test_unique_1d_sorted_int32():
237	    x = Tensor(np.array([1, 1, 2, 4, 4, 4, 7, 8, 8]).astype(np.int32))
238	    exp_output = np.array([1, 2, 4, 7, 8, 4, 7, 8, 8]).astype(np.int32)
239	    exp_idx = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4]).astype(np.int32)
240	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
241	    net = NetUnique()
242	    x_unique, x_idx = net(x)
243	    assert (x_unique.asnumpy() == exp_output).all()
244	    assert (x_idx.asnumpy() == exp_idx).all()
245	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
246	    net = NetUnique()
247	    x_unique, x_idx = net(x)
248	    assert (x_unique.asnumpy() == exp_output).all()
249	    assert (x_idx.asnumpy() == exp_idx).all()
250	
251	
252	@pytest.mark.level0
253	@pytest.mark.platform_x86_gpu_training
254	@pytest.mark.env_onecard
255	def test_unique_zeros_int32():
256	    x = Tensor(np.zeros(1000).astype(np.int32))
257	    exp_output = np.zeros(1000).astype(np.int32)
258	    exp_idx = np.zeros(1000).astype(np.int32)
259	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
260	    net = NetUnique()
261	    x_unique, x_idx = net(x)
262	    assert (x_unique.asnumpy() == exp_output).all()
263	    assert (x_idx.asnumpy() == exp_idx).all()
264	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
265	    net = NetUnique()
266	    x_unique, x_idx = net(x)
267	    assert (x_unique.asnumpy() == exp_output).all()
268	    assert (x_idx.asnumpy() == exp_idx).all()
269	
270	
271	@pytest.mark.level0
272	@pytest.mark.platform_x86_gpu_training
273	@pytest.mark.env_onecard
274	def test_unique_large_int32():
275	    x_np1 = np.arange(100)
276	    x_np2 = np.arange(100, 200)
277	    x_np3 = np.arange(200, 300)
278	    x_np = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3))
279	    x = Tensor(x_np.astype(np.int32))
280	    exp_output = np.arange(300).astype(np.int32)
281	    exp_idx = np.concatenate((x_np1, x_np2, x_np3, x_np1, x_np2, x_np3, x_np1, x_np2, x_np3)).astype(np.int32)
282	    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
283	    net = NetUnique()
284	    x_unique, x_idx = net(x)
285	    assert (x_unique.asnumpy()[:300] == exp_output).all()
286	    assert (x_idx.asnumpy() == exp_idx).all()
287	    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
288	    net = NetUnique()
289	    x_unique, x_idx = net(x)
290	    assert (x_unique.asnumpy()[:300] == exp_output).all()
291	    assert (x_idx.asnumpy() == exp_idx).all()
