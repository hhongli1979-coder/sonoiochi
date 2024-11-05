#include<iostream>
#include<vector>
#include<queue>
#include<algorithm>
#define ll long long int
using namespace std;
struct Msg
{
	ll type,inst,exe,dline;
	//dline:start to be processed
	//exe:processing time
};
struct core
{
	ll num,dead;
	vector<ll>sg;
	bool operator <(const core &a)const
	{
		if(a.dead==dead)
		{
			if(a.sg.size()==sg.size())
			{
				return a.num<num;
			}
			return a.sg.size()<sg.size();
		}
		return a.dead<dead;
	}
};
vector<core>Co;
priority_queue<core>Cq;
vector<Msg>Ms;
bool cmp(const Msg &a,const Msg &b)
{
	if(a.dline==b.dline)
	{
		return a.exe>b.exe;
	}
	return a.dline<b.dline;
}
int main()
{
	Msg mg;
	core c;
  ll N,M,C;
  cin>>N>>M>>C;
  vector<ll>g;
  for(ll i=0;i<M;i++)
  {
  	c.num=i;
  	c.dead=0;
  	c.sg=g;
  	Co.push_back(c);
  	Cq.push(c);
  }
  for(ll i=0;i<N;i++)
  {
  	cin>>mg.type>>mg.inst>>mg.exe>>mg.dline;
  	Ms.push_back(mg);
  }
  sort(Ms.begin(),Ms.end(),cmp);
  for(ll i=0;i<N;i++)
  {
  	c=Cq.top();
  	Cq.pop();
  	c.sg.push_back(i);
  	Co[c.num].sg.push_back(i);
  	c.dead+=Ms[i].exe;
  	Co[c.num].dead+=Ms[i].exe;
  }
  /*ll t=0;
  for(long int j=0;j<M;j++)
  {
  	t=j;
  	long int p=(N-j-1)/M+1;
  	cout<<p<<" ";
  	for(long int i=0;i<p;i++)
  	{
  	cout<<Ms[t].type<<" "<<Ms[t].inst<<" ";
	  t+=N/M;	
	}
	cout<<endl;
  }*/
  for(ll j=0;j<M;j++)
  {
  	long int p=Co[j].sg.size();
  	cout<<p<<" ";
  	for(long int i=0;i<p;i++)
  	{
  		cout<<Ms[Co[j].sg[i]].type<<" "<<Ms[Co[j].sg[i]].inst;
	  }
	  cout<<endl;
  }
  return 0;
}