package java.com.mindspore.emojigame.ui;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Rect;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import androidx.annotation.Nullable;

import java.com.mindspore.emojigame.App;
import java.com.mindspore.emojigame.data.CachedData;

public class DrawView extends View {

    private static final float PAINT_WIDTH = 15f;
    private static final int DRAW_PADDING = 20;

    private final Path mDisplayPath = new Path();
    private final Rect mDrawBounds = new Rect();
    private final Rect mViewBounds = new Rect();

    private final Paint mPathPaint = new Paint();
    private final Paint mRedBoxPaint = new Paint();

    private float mLastX = 0f;
    private float mLastY = 0f;

    private boolean mIsDrawBorderVisible = false;

    private OnDrawListener mDrawListener;

    public DrawView(Context context) {
        super(context);
        initialize();
    }

    public DrawView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        initialize();
    }

    public DrawView(Context context, @Nullable AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        initialize();
    }

    public DrawView(Context context, @Nullable AttributeSet attrs, int defStyleAttr, int defStyleRes) {
        super(context, attrs, defStyleAttr, defStyleRes);
        initialize();
    }

    private void initialize() {
        mPathPaint.setAntiAlias(true);
        mPathPaint.setDither(true);
        mPathPaint.setColor(Color.WHITE);
        mPathPaint.setStyle(Paint.Style.STROKE);
        mPathPaint.setStrokeJoin(Paint.Join.BEVEL);
        mPathPaint.setStrokeCap(Paint.Cap.ROUND);
        mPathPaint.setStrokeWidth(PAINT_WIDTH);

        mRedBoxPaint.setColor(Color.RED);
        mRedBoxPaint.setStyle(Paint.Style.STROKE);
        mRedBoxPaint.setStrokeWidth(PAINT_WIDTH);
        mRedBoxPaint.setPathEffect(new DashPathEffect(new float[]{50, 20}, 0));
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);

        mViewBounds.set(0, 0, w, h);
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        super.onMeasure(widthMeasureSpec, widthMeasureSpec);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);

        canvas.drawPath(mDisplayPath, mPathPaint);

        if (CachedData.getInstance().isDebugMode() && mIsDrawBorderVisible && !mDrawBounds.isEmpty())
            canvas.drawRect(mDrawBounds.left - DRAW_PADDING, mDrawBounds.top - DRAW_PADDING, mDrawBounds.right + DRAW_PADDING, mDrawBounds.bottom + DRAW_PADDING, mRedBoxPaint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        switch (event.getAction()) {
            case MotionEvent.ACTION_DOWN: {
                onTouchDown(event.getX(), event.getY());
                break;
            }
            case MotionEvent.ACTION_MOVE: {
                onTouchMove(event.getX(), event.getY());
                break;
            }
            case MotionEvent.ACTION_UP: {
                onTouchUp(event.getX(), event.getY());
                break;
            }
        }

        mLastX = event.getX();
        mLastY = event.getY();

        return true;
    }

    private void onTouchDown(float x, float y) {
        mIsDrawBorderVisible = false;

        mDisplayPath.moveTo(x, y);

        if (mDrawBounds.isEmpty()) mDrawBounds.set((int) x-1, (int) y-1, (int) x+1, (int) y+1);
        else mDrawBounds.union((int) Math.min(mDrawBounds.left, x),
                (int) Math.min(mDrawBounds.top, y),
                (int) Math.max(mDrawBounds.right, x),
                (int) Math.max(mDrawBounds.bottom, y));

        invalidate();
    }

    private void onTouchMove(float x, float y) {

        if (mViewBounds.contains((int) x, (int) y)) {

            if (mViewBounds.contains((int) mLastX, (int) mLastY))
                mDisplayPath.quadTo(mLastX, mLastY, (x + mLastX) / 2, (y + mLastY) / 2);
            else
                mDisplayPath.moveTo(x, y);

            mDrawBounds.union((int) Math.min(mDrawBounds.left, x),
                    (int) Math.min(mDrawBounds.top, y),
                    (int) Math.max(mDrawBounds.right, x),
                    (int) Math.max(mDrawBounds.bottom, y));
        }

        invalidate();
    }

    private void onTouchUp(float x, float y) {

        if (mViewBounds.contains((int) x, (int) y))
            mDisplayPath.lineTo(x, y);

        mDrawBounds.union((int) Math.min(mDrawBounds.left, x),
                (int) Math.min(mDrawBounds.top, y),
                (int) Math.max(mDrawBounds.right, x),
                (int) Math.max(mDrawBounds.bottom, y));

        mIsDrawBorderVisible = true;

        invalidate();

        if (mDrawListener != null)
            mDrawListener.onDrawComplete(getCroppedBitmap());
    }

    public void setDrawListener(OnDrawListener listener) {
        mDrawListener = listener;
    }

    public void reset() {
        mDisplayPath.reset();
        mDrawBounds.setEmpty();
    }

    public void resetAndInvalidate() {
        mDisplayPath.reset();
        mDrawBounds.setEmpty();

        invalidate();
    }

    public boolean isEmpty() {
        return mDisplayPath.isEmpty() && mDrawBounds.isEmpty();
    }

    public Bitmap getCroppedBitmap() {
        Bitmap bitmap = Bitmap.createBitmap(mDrawBounds.width() + 2*DRAW_PADDING, mDrawBounds.height() + 2*DRAW_PADDING, Bitmap.Config.ARGB_8888);
        bitmap.eraseColor(Color.BLACK);

        Path offsetPath = new Path();
        mDisplayPath.offset(-mDrawBounds.left + DRAW_PADDING, -mDrawBounds.top + DRAW_PADDING, offsetPath);

        Canvas canvas = new Canvas(bitmap);
        canvas.drawPath(offsetPath, mPathPaint);

        return bitmap;
    }

    interface OnDrawListener {
        void onDrawComplete(Bitmap bitmap);
    }

}
