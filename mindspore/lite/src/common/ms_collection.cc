#include "ms_collection.h"

namespace mindspore {
namespace predict_c {

//Entry: head + data
//the below implementation cannot support one element in multiple lists.
Entry* InsertEntry(Entry* list, Entry* data){
  data->next = list;
  data->prev = NULL;
  if(list){
    list->prev = data;
  }
  return data;
};

Entry* RemoveEntry(Entry* list, Entry* data){
  if(list == NULL){
    return list;
  }

  if(list == data){
    if(list->next){
      list->next->prev = NULL;

    }
    return list->next;
  }

  Entry* head = list;
  while(list->next){
    if(list->next == data){
      list->next = data->next;
      if(data->next){
        data->next->prev = list;
      }
      break;
    }
    list = list->next;
  }
  return head;
};

}
}