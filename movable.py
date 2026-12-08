"""Independent stroke layers and pinch selection; no changes to hand tracking."""
import math
import cv2
import numpy as np
from drawing import Drawing

# Stores each drawing as its own movable object.
class InkObject:
    def __init__(self,x,y,ink,mask,highlight,shape=None):
        self.x,self.y=x,y
        self.ink,self.mask,self.highlight=ink,mask,highlight
        self.h,self.w=mask.shape
        self.shape=shape
    # Get the position and size of the object.
    @property
    def rect(self): return self.x,self.y,self.w,self.h
    # Check if the finger is on or near the drawing.
    def hit(self,x,y):
        x,y=int(x-self.x),int(y-self.y)
        r=18
        if self.shape and 0<=x<self.w and 0<=y<self.h:
            return True
        a,b=max(0,x-r),min(self.w,x+r+1)
        c,d=max(0,y-r),min(self.h,y+r+1)
        return a<b and c<d and (np.any(self.mask[c:d,a:b]) or np.any(self.highlight[c:d,a:b]))

# Use the original drawing tools while keeping strokes separate.
class ObjectDrawing(Drawing):
    def __init__(self,width,height):
        super().__init__(width,height)
        self.width,self.height=width,height
        self.objects=[]
        self._dirty=False
    # Save the finished stroke as an object.
    def _commit(self):
        if not self._dirty: return
        mask=cv2.bitwise_or(self.ink_mask,self.highlight_mask)
        x,y,w,h=cv2.boundingRect(mask)
        if w and h:
            sl=np.s_[y:y+h,x:x+w]
            self.objects.append(InkObject(x,y,self.ink[sl].copy(),self.ink_mask[sl].copy(),self.highlight_mask[sl].copy(),self.last_shape))
        # Reset the temporary layers for the next stroke.
        self.ink.fill(0); self.ink_mask.fill(0); self.highlight_mask.fill(0)
        self._dirty=False
        self.last_shape=None
    # Finish the current stroke and save it.
    def stop(self):
        super().stop()
        self._commit()
    def stroke(self,point,mode):
        if mode != self.previous_mode:
            self.stop()
        # Erase from the saved drawing objects.
        if mode=='erase':
            a=self.previous if self.previous is not None else point
            r=max(3,int(self.eraser_radius))
            for obj in self.objects:
                p=tuple(int(round(v-o)) for v,o in zip(a,(obj.x,obj.y)))
                q=tuple(int(round(v-o)) for v,o in zip(point,(obj.x,obj.y)))
                for layer in (obj.ink,obj.mask,obj.highlight):
                    cv2.line(layer,p,q,0,2*r,cv2.LINE_8); cv2.circle(layer,q,r,0,-1)
            # Remove objects that have been completely erased.
            self.objects[:]=[o for o in self.objects if np.any(o.mask) or np.any(o.highlight)]
            self.previous=point; self.previous_mode=mode
            return
        # Split exactly where the original smoothing engine breaks a stroke.
        if not self.direct_tracking and self.previous is not None and math.dist(point,self.previous)>self.JUMP_LIMIT:
            self.stop()
        super().stroke(point,mode)
        self._dirty=True
    # Clear the canvas and all saved objects.
    def clearCanvas(self):
        self._dirty=False
        super().clearCanvas(); self.objects.clear()
    # Draw the saved objects over the background.
    def render(self,background=None):
        base=np.zeros_like(self.ink) if background is None else background.copy()
        highlights=np.zeros_like(self.highlight_mask)
        for o in self.objects:
            sl=np.s_[o.y:o.y+o.h,o.x:o.x+o.w]
            keep=cv2.cvtColor(cv2.bitwise_not(o.mask),cv2.COLOR_GRAY2BGR)
            base[sl]=cv2.add(cv2.multiply(base[sl],keep,scale=1/255),o.ink)
            highlights[sl]=np.maximum(highlights[sl],o.highlight)
        # Include the stroke that is currently being drawn.
        if self._dirty:
            keep=cv2.cvtColor(cv2.bitwise_not(self.ink_mask),cv2.COLOR_GRAY2BGR)
            base=cv2.add(cv2.multiply(base,keep,scale=1/255),self.ink)
            highlights=np.maximum(highlights,self.highlight_mask)
        # Blend the yellow highlights over the drawing.
        if cv2.countNonZero(highlights):
            amount=cv2.cvtColor(cv2.convertScaleAbs(highlights,alpha=.35),cv2.COLOR_GRAY2BGR)
            base=cv2.add(cv2.multiply(base,cv2.bitwise_not(amount),scale=1/255),cv2.multiply(self._tint,amount,scale=1/255))
        return base

# Handle selecting and moving objects with a pinch.
class PinchMove:
    # Hold the pinch for 0.75 seconds to select an object.
    HOLD=.75
    def __init__(self,width,height,top,bottom):
        self.width,self.height,self.top,self.bottom=width,height,top,bottom
        self.reset()
    # Reset the current selection and progress.
    def reset(self):
        self.target=None; self.started=None; self.progress=0.; self.grabbed=False; self.offset=None; self.last=None; self.closed=False
    def update(self,hands,now,board,boxes,enabled=True):
        # Only allow moving when one hand is detected and the tool is enabled.
        if not enabled or len(hands)!=1:
            self.reset(); return False
        p=hands[0].landmark
        def xy(i): return p[i].x*self.width,p[i].y*self.height
        palm=max(math.dist(xy(0),xy(9)),math.dist(xy(5),xy(17)),1.)
        # Measure the distance between the thumb and index finger.
        gap=math.dist(xy(4),xy(8))/palm
        # Hysteresis avoids dropping an object from minor landmark jitter.
        closed=gap < (.40 if self.closed else .26)
        # Reset if hand tracking was interrupted.
        if self.last is not None and now-self.last>.4:
            self.reset()
        self.last=now; self.closed=closed
        # Release the object when the pinch opens.
        if not closed:
            self.reset()
            # Hover feedback only for the index-only pause gesture.
            from gestures import fingers_up
            if fingers_up(hands[0])==(True,False,False,False):
                x,y=xy(8)
                self.target=next((b for b in reversed(boxes) if b.contains(x,y)),None)
                if self.target is None:
                    self.target=next((o for o in reversed(board.objects) if o.hit(x,y)),None)
            return False
        # Find the center of the pinch.
        x,y=tuple((a+b)/2 for a,b in zip(xy(4),xy(8)))
        # Move the selected object and keep it within the canvas.
        if self.grabbed:
            o=self.target
            o.x=int(max(0,min(self.width-o.w,x-self.offset[0])))
            lo=min(self.top,max(0,self.height-o.h)); hi=max(lo,min(self.height-o.h,self.bottom-o.h))
            o.y=int(max(lo,min(hi,y-self.offset[1])))
            return True
        # Check text boxes first, then drawing objects.
        candidate=next((b for b in reversed(boxes) if b.contains(x,y)),None)
        if candidate is None:
            candidate=next((o for o in reversed(board.objects) if o.hit(x,y)),None)
        # Restart the timer when the selected object changes.
        if candidate is not self.target or self.started is None:
            self.target=candidate; self.started=now; self.progress=0.
        if candidate is not None:
            if self.started is None: self.started=now
            # Update the selection progress until it reaches 100%.
            self.progress=min(1.,(now-self.started)/self.HOLD)
            if self.progress>=1:
                self.grabbed=True; self.offset=(x-candidate.x,y-candidate.y)
        # Only intercept a pinch that is on an object, or already dragging.
        return self.target is not None
    # Show the selection box, percentage, and progress bar.
    def draw(self,image):
        if self.target is None: return
        x,y,w,h=self.target.rect
        # Use green when moving and yellow when selecting.
        color=(80,255,80) if self.grabbed else (0,220,255)
        a=(max(0,x-6),max(self.top,y-6)); b=(min(self.width-1,x+w+6),min(self.bottom,y+h+6))
        cv2.rectangle(image,a,b,color,2)
        label=f'{int(self.progress*100)}%' + (' MOVING' if self.grabbed else ' HOLD PINCH')
        cv2.putText(image,label,(a[0]+3,max(self.top+18,a[1]-8)),0,.55,color,2,cv2.LINE_AA)
        cv2.line(image,(a[0],b[1]),(a[0]+int((b[0]-a[0])*self.progress),b[1]),color,4)
