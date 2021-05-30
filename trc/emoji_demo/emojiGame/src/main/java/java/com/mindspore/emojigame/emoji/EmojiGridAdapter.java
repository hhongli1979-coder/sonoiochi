package java.com.mindspore.emojigame.emoji;

import android.view.LayoutInflater;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.recyclerview.widget.RecyclerView;

import java.com.mindspore.Constants;
import java.com.mindspore.emojigame.data.CachedData;
import java.com.mindspore.emojigame.databinding.ItemViewEmojiBinding;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class EmojiGridAdapter extends RecyclerView.Adapter<EmojiViewHolder> implements EmojiGridSelectionListener {

    private final List<Integer> mEmojiLabels;

    private final Set<Integer> mSelectedEmoji = new HashSet<>(CachedData.getInstance().getEmojiQuantity());

    public EmojiGridAdapter() {
        mEmojiLabels = new ArrayList<>(Constants.emojiMap.keySet());
    }

    @NonNull
    @Override
    public EmojiViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        return new EmojiViewHolder(ItemViewEmojiBinding.inflate(LayoutInflater.from(parent.getContext()), parent, false), this);
    }

    @Override
    public void onBindViewHolder(@NonNull EmojiViewHolder holder, int position) {
        int label = mEmojiLabels.get(holder.getAdapterPosition());
        holder.bind(mEmojiLabels.get(holder.getAdapterPosition()), Constants.emojiMap.get(label), mSelectedEmoji.contains(label));
    }

    @Override
    public int getItemCount() {
        return Constants.emojiMap.size();
    }

    @Override
    public boolean onEmojiSelectionChanged(int label, boolean selected) {
        if (!selected) {
            mSelectedEmoji.remove((Integer) label);
            return true;
        }

        if (mSelectedEmoji.size() == CachedData.getInstance().getEmojiQuantity())
            return false;

        mSelectedEmoji.add(label);
        return true;
    }

    public Set<Integer> getSetSelectedLabels() {
        return mSelectedEmoji;
    }

    public ArrayList<Integer> getSelectedLabels() {
        return new ArrayList<>(mSelectedEmoji);
    }

}
