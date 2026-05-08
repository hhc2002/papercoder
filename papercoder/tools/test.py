class Listnode:
    def __init__(self,val,next=None):
        self.val=val
        self.next=next



def delete(head,len):
    #dummy=Listnode(0)
    #dummy.next=head
    cur=head
    t=0
    while len>=3:
        t+=1
        cur=cur.next
        if t==3 :
            cur.next=cur.next.next
            len-=1
            t=0
    return cur

n1=Listnode(1)
n2=Listnode(2)
n3=Listnode(3)

n1.next=n2
n2.next=n3

delete(n1,3)
print("finish")