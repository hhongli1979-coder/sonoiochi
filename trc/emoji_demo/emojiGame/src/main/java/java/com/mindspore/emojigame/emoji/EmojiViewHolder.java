package java.com.mindspore.emojigame.emoji;

import android.view.View;
import android.widget.CompoundButton;

import androidx.annotation.NonNull;
import androidx.recyclerview.widget.RecyclerView;

import java.com.mindspore.emojigame.databinding.ItemViewEmojiBinding;

public class EmojiViewHolder extends RecyclerView.ViewHolder implements View.OnClickListener, CompoundButton.OnCheckedChangeListener {

    private ItemViewEmojiBinding mViewBinding;

    private EmojiGridSelectionListener mSelectionListener;

    public EmojiViewHolder(@NonNull ItemViewEmojiBinding viewBinding, EmojiGridSelectionListener selectionListener) {
        super(viewBinding.getRoot());

        mViewBinding = viewBinding;
        mSelectionListener = selectionListener;

        mViewBinding.smileView.setOnClickListener(this);
    }

    void bind(int label, int drawableResId, boolean selected) {
        mViewBinding.smileView.setTag(label);
        mViewBinding.checkBoxView.setTag(label);

        mViewBinding.smileView.setSelected(selected);
        mViewBinding.checkBoxView.setChecked(selected);

        mViewBinding.smileView.setImageResource(drawableResId);

        mViewBinding.checkBoxView.setOnCheckedChangeListener(this);
    }

    @Override
    public void onClick(View v) {
        performSelection((int) v.getTag(), !v.isSelected());
    }

    @Override
    public void onCheckedChanged(CompoundButton buttonView, boolean isChecked) {
        performSelection((int) buttonView.getTag(), isChecked);
    }

    private void performSelection(int label, boolean selected) {
        mViewBinding.checkBoxView.setOnCheckedChangeListener(null);

        if (mSelectionListener.onEmojiSelectionChanged(label, selected)) {
            mViewBinding.smileView.setSelected(selected);
            mViewBinding.checkBoxView.setChecked(selected);
        } else {
            mViewBinding.smileView.setSelected(false);
            mViewBinding.checkBoxView.setChecked(false);
        }

        mViewBinding.checkBoxView.setOnCheckedChangeListener(this);
    }

}
