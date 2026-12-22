# Create model training
import copy
import torch


def get_device():
    """Select CUDA, Apple MPS, or CPU without hardcoding a single backend."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(model, criterion, optimizer, scheduler, train_loader, val_loader, num_epochs=20):
    # Get correct device
    device = get_device()
    model = model.to(device)

    highest_accuracy = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    def update_model(loader, training):
        current_loss = 0.0
        current_correct = 0
        sample_count = 0
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            with torch.set_grad_enabled(training):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)

                loss = criterion(outputs, labels)

                if training:
                    loss.backward()
                    optimizer.step()

            batch_size = inputs.size(0)
            current_loss += loss.item() * batch_size
            current_correct += torch.sum(preds == labels.data)
            sample_count += batch_size
        return current_loss, current_correct, sample_count

    for epoch in range(num_epochs):
        print("Epoch: {}".format(epoch + 1))

        # train phase
        model.train()
        train_loss, train_correct, train_samples = update_model(train_loader, True)
        scheduler.step()

        epoch_train_loss = train_loss / train_samples
        epoch_train_accuracy = train_correct.item() / train_samples
        print("Phase: Train  Loss: {} Accuracy: {}".format(epoch_train_loss, epoch_train_accuracy))

        # val phase
        model.eval()
        val_loss, val_correct, val_samples = update_model(val_loader, False)

        epoch_val_loss = val_loss / val_samples
        epoch_val_accuracy = val_correct.item() / val_samples
        print("Phase: Validation  Loss: {} Accuracy: {}".format(epoch_val_loss, epoch_val_accuracy))

        history["train_loss"].append(float(epoch_train_loss))
        history["train_accuracy"].append(float(epoch_train_accuracy))
        history["val_loss"].append(float(epoch_val_loss))
        history["val_accuracy"].append(float(epoch_val_accuracy))

        if epoch_val_accuracy > highest_accuracy:
            highest_accuracy = epoch_val_accuracy
            best_model_weights = copy.deepcopy(model.state_dict())

    print("Training finished. Highest accuracy: {}".format(highest_accuracy))
    model.load_state_dict(best_model_weights)
    model.training_history = history
    return model
