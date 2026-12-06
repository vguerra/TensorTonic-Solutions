## Low-rank updates

Fine-tuning changes the weights only a little, and LoRA bets that the change can be written as the product of two thin matrices. B starts at zero, so training begins from exactly the pretrained model.

## Where the memory goes

With full fine-tuning every parameter carries a gradient and two Adam averages. With LoRA the base only has to be stored, and the optimizer works on a few million adapter numbers instead of billions.