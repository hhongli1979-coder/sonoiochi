#include<stdio.h>
#define swap(a,b){int temp=a;a=b;b=temp;}
int arr[10];
int Par(int left,int right)
{
int i=left,temp=arr[left];
for(int j=left;j<right;j++)
{
    if(arr[j]<temp)
    {
        swap(arr[i],arr[j]);
        i++;
    }
}
swap(arr[i],arr[right]);
return i;
}
void QSort(int left,int right)
{
 if(left<right)
 {
    int i=Par(left,right);
    QSort(left,i-1);
    QSort(i+1,right);
 }
}
int main()
{
    int n;
    scanf("%d",&n);
    for(int i=0;i<n;i++)
    {
        scanf("%d",&arr[i]);
    }
    printf("\n");
    QSort(0,n-1);
    printf("\n");
    for(int i=0;i<n;i++)
    {
        printf("%d ",arr[i]);
    }
    return 0;
}